"""Second pass over full-resolution scan crops for elbows missing in the overview."""
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from bends import candidate, corner_geometry, trim_pipes
from semantics import distance
from site_pipes import file_samples, pooled, samples


def search_boxes(objects):
    """Reuse the pipe crop reader with a box enclosing the complete bend search sphere."""
    pipes = [o for o in objects if o["type"]=="pipe" and "pipeIds" not in o]
    busy = {(pid,end) for o in objects for link in [o,*o.get("gapReviews",[])]
            if "pipeIds" in link for pid,end in zip(link["pipeIds"],link["ends"])}
    busy.update((o["id"],c["end"]) for o in pipes for c in o.get("contacts",[]))
    for a,b in combinations(pipes,2):
        geom = corner_geometry(a,b)
        if geom is None:
            continue
        corner,_,_,ends,r,_,_,high,_ = geom
        ids = [a["id"],b["id"]]
        if busy.intersection(zip(ids,ends)):
            continue
        reach = high+r+.03
        yield dict(pipeIds=ids,center=corner,axis=np.array([0.,0.,1.]),radius=reach,length=2*reach)


def validate_arc(o,points):
    """Check a fixed arc on unused returns. Reject evidence explained by straight pipes."""
    start,end = o["startDir"],o["endDir"]
    radius,turn = o["radius"],o["bendRadius"]
    tol = min(.012,.105*radius)
    err = distance(points,o,None)
    near = err<=.025
    good = err<=tol
    if good.sum()<64 or good.sum()<.8*near.sum() or np.median(err[near])>min(.005,.62*tol):
        return
    x,y,z = ((points[good]-o["bendOrigin"])@np.column_stack([start,end,np.cross(start,end)])).T
    theta = np.arctan2(y,x)
    slices = np.histogram(theta,8,(0,np.pi/2))[0]
    curved = (abs(np.hypot(turn-x,z)-radius)>1.8*tol)&(abs(np.hypot(turn-y,z)-radius)>1.8*tol)
    central = np.histogram(theta[curved],4,(.32,np.pi/2-.32))[0]
    if slices.min()<5 or central.min()<3:
        return
    return dict(within=int(good.sum()),near=int(near.sum()),slices=slices.tolist(),
                curved=central.tolist(),median=float(np.median(err[near])),tolerance=tol)


def evaluate(a,b,scans):
    train,held = {},{}
    for name,p in scans.items():
        mask = np.random.default_rng(42).random(len(p))<.2
        train[name],held[name] = p[~mask],p[mask]
    cloud = pooled(train)
    fit = candidate(a,b,cloud,cKDTree(cloud))
    if not fit:
        return None,"noArc"
    _,o,trim = fit
    check = validate_arc(o,pooled(held))
    if not check:
        return None,"weakSupport"
    # Check the final 3-D pipe port positions, including any skew of the two axes.
    offsets = []
    for pipe,sign,amount,key in zip((a,b),o["ends"],trim,("startDir","endDir")):
        tip = pipe["center"]+sign*np.asarray(pipe["axis"])*(pipe["length"]/2-amount)
        offsets.append(float(np.linalg.norm(tip-o["bendOrigin"]-o["bendRadius"]*o[key])))
    if max(offsets)>.0099:
        return None,"offset"
    witnesses = []
    for name,p in train.items():
        one = candidate(a,b,p,cKDTree(p))
        if not one:
            continue
        delta = abs(one[1]["bendRadius"]-o["bendRadius"])
        if delta>max(.020,.06*o["bendRadius"]):
            return None,"inconsistent"
        if delta<=min(.010,.04*o["bendRadius"]):
            witnesses.append(name)
    if not witnesses:
        return None,"noWitness"
    preview = pooled(scans)
    if len(preview)>3000:
        preview = np.random.default_rng(42).choice(preview,3000,replace=False)
    check.update(portOffsets=offsets,witnesses=witnesses,
                 pointsMM=np.rint((preview-o["center"])*1000).astype(int).tolist())
    o.update(method="dense-arc",bendCheck=check,blocks=[],stationsSeen=[n for n in witnesses if n!="input"])
    return (o,trim),"accepted"


def recover(objects,origin,*,stations=None,cloud=None,units="m"):
    boxes = list(search_boxes(objects))
    if not boxes:
        return
    index = {o["id"]:o for o in objects}
    crops = (samples(stations,origin,boxes,index) if cloud is None else
             file_samples(cloud,units,origin,boxes))
    decisions,ports = Counter(),Counter()
    options = []
    for box,scans in zip(boxes,crops,strict=True):
        a,b = (index[k] for k in box["pipeIds"])
        result,reason = evaluate(a,b,scans)
        if result is None:
            decisions[reason] += 1
            continue
        obj,trim = result
        ends = list(zip(obj["pipeIds"],obj["ends"]))
        ports.update(ends)
        options.append((obj,trim,ends))
    # Never choose between competing fits at one port or trim away a shared segment.
    unique = [(obj,trim,ends) for obj,trim,ends in options if all(ports[p]==1 for p in ends)]
    decisions["ambiguous"] = len(options)-len(unique)
    cuts = Counter()
    for obj,trim,ends in unique:
        for (i,_),amount in zip(ends,trim):
            cuts[i] += amount
    next_id = max(index)+1
    for obj,trim,ends in unique:
        if any(index[i]["length"]-cuts[i]<.2 for i,_ in ends):
            decisions["short"] += 1
            continue
        trim_pipes(index,ends,trim)
        obj["id"] = next_id
        next_id += 1
        objects.append(obj)
        decisions["accepted"] += 1
    return dict(checked=len(boxes),added=decisions["accepted"],decisions=dict(decisions),
                sources=len({n for scans in crops for n in scans}))
