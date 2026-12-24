"""Join a measured side branch to an unbroken run, retaining the remote pipe ends."""
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from site_pipes import file_samples, pooled, samples


CSV_COLUMNS = ["Трубы тройника ID","Диаметр ответвления, мм","Точек на стыке тройника"]


def csv_fields(o):
    if o["type"]!="tee":
        return [""]*len(CSV_COLUMNS)
    return [", ".join(map(str,o["pipeIds"])),round(o["branchRadius"]*2000,2),o["teeCheck"]["saddle"]]


def candidates(objects):
    pipes = [p for p in objects if p["type"]=="pipe" and "pipeIds" not in p]
    if len(pipes)<2:
        return
    busy = {(i,e) for o in objects for link in [o,*o.get("gapReviews",[])]
            if "pipeIds" in link for i,e in zip(link["pipeIds"],link["ends"])}
    busy.update((p["id"],c["end"]) for p in pipes for c in p.get("contacts",[]))
    # Do not split runs with unresolved gap reviews or equipment attachments.
    protected = {i for p in pipes for g in p.get("gapReviews",[]) for i in g["pipeIds"]}
    protected.update(p["id"] for p in pipes if p.get("contacts"))
    axes = np.array([p["axis"] for p in pipes])
    centers = np.array([p["center"] for p in pipes])
    lengths = np.array([p["length"] for p in pipes])
    radii = np.array([p["radius"] for p in pipes])
    for branch in pipes:
        r = branch["radius"]
        for end in (-1,1):
            if (branch["id"],end) in busy:
                continue
            outward = -end*np.asarray(branch["axis"])
            tip = branch["center"]-outward*branch["length"]/2
            # Closest points on the two infinite axes. h is the tip's distance
            # along the outward direction, t the junction station on the run.
            delta = tip-centers
            dot = axes@outward
            z = np.sum(delta*axes,axis=1)
            h = (delta@outward-dot*z)/np.maximum(.01,1-dot*dot)
            t = z-dot*h
            offset = delta-h[:,None]*outward-t[:,None]*axes
            lateral = np.linalg.norm(offset,axis=1)
            ok = ((abs(dot)<=.005)&(lateral<=min(.015,.15*r))&(r<=1.05*radii)&
                  (h>=-.55*radii)&(h<=radii+.08)&(lengths/2-abs(t)>=r+.28)&
                  (branch["length"]+h>=radii+.28))
            for i in np.flatnonzero(ok):
                main = pipes[i]
                if main["id"] in protected:
                    continue
                axis = axes[i]
                direction = outward-dot[i]*axis
                direction /= np.linalg.norm(direction)
                base = centers[i]+axis*t[i]
                reach = 2*max(r,radii[i])+.18
                # Fitting boundaries are modelling cuts, not measured weld locations.
                yield dict(pipeIds=[main["id"],branch["id"]],end=end,center=base,
                           axis=axis,radius=reach,length=2*reach,branchDir=direction,
                           offset=offset[i],station=float(t[i]),height=float(h[i]))


def geometry(box,main,branch):
    radius = main["radius"]
    small = min(radius,branch["radius"])
    return dict(type="tee",method="scan-tee",center=box["center"]+box["offset"]/2,
                axis=box["axis"],branchDir=box["branchDir"],radius=radius,
                branchRadius=small,length=2*(small+.08),branchLength=radius+.08)


def evidence(o,p):
    """Require three continuous cylindrical arms, a saddle and no fourth arm or plug."""
    axis,side = o["axis"],o["branchDir"]
    x,y,z = ((p-o["center"])@np.column_stack([side,np.cross(axis,side),axis])).T
    R,r = o["radius"],o["branchRadius"]
    run,branch = np.hypot(x,y)-R,np.hypot(y,z)-r
    tol = min(.012,.15*r)
    # Interior returns can indicate an unbroken wall or a cap across the opening.
    inside = (x>0)&(run<-.022)&(branch<-.022)
    wall = (x>0)&(abs(run)<tol)&(branch<-.022)
    fourth = (x< -R-.02)&(x> -R-.16)&(abs(branch)<tol)
    if (inside|wall).sum()>=8 or fourth.sum()>=12:
        return
    seam = (x>0)&(abs(run)<.015)&(abs(branch)<.015)
    sectors = np.histogram(np.arctan2(y[seam],z[seam]),12,(-np.pi,np.pi))[0]
    if seam.sum()<30 or (sectors>=3).sum()<5 or min((seam&(z>0)).sum(),(seam&(z<0)).sum())<6:
        return
    arms = []
    for pos,angle,error,start in ((-z,np.arctan2(y,x),run,r),(z,np.arctan2(y,x),run,r),
                                  (x,np.arctan2(y,z),branch,R)):
        near = (pos>start)&(pos<start+.16)&(abs(error)<.025)
        good = near&(abs(error)<=tol)
        if good.sum()<60 or good.sum()<.70*near.sum():
            return
        median = float(np.median(abs(error[near])))
        hist = np.histogram2d(pos[good],angle[good],(4,16),range=((start,start+.16),(-np.pi,np.pi)))[0]
        if median>min(.006,.65*tol) or (hist>0).sum(1).min()<4 or hist.sum(1).min()<8:
            return
        arms.append(dict(within=int(good.sum()),median=median,sectors=(hist>0).sum(1).tolist()))
    return dict(arms=arms,saddle=int(seam.sum()),sectors=int((sectors>=3).sum()))


def insert(objects,box,o,main,branch,next_id):
    """Cut the run on both sides. Transfer any existing positive-end link to the new half."""
    axis,half = o["axis"],o["length"]/2
    t,old = box["station"],main["length"]/2
    mid = np.asarray(main["center"])
    other = dict(main,id=next_id,splitFrom=main["id"])
    for p in (main,other,branch):
        p.pop("scanCheck",None)
        p.pop("endCheck",None)
    main.update(center=mid+axis*((t-half-old)/2),length=old+t-half)
    other.update(center=mid+axis*((t+half+old)/2),length=old-t-half)
    for link in objects:
        if "pipeIds" in link:
            for i,port in enumerate(zip(link["pipeIds"],link["ends"])):
                if port==(main["id"],1):
                    link["pipeIds"][i] = other["id"]
    cut = o["branchLength"]-box["height"]
    branch["center"] = branch["center"]-box["end"]*np.asarray(branch["axis"])*cut/2
    branch["length"] -= cut
    o.update(id=next_id+1,pipeIds=[main["id"],other["id"],branch["id"]],ends=[1,-1,box["end"]])
    objects.extend([other,o])


def recover(objects,origin,*,stations=None,cloud=None,units="m",points=None):
    boxes = list(candidates(objects))
    if not boxes:
        return
    index = {o["id"]:o for o in objects}
    if stations is not None:
        crops = samples(stations,origin,boxes,index)
    elif cloud is not None:
        crops = file_samples(cloud,units,origin,boxes)
    else:
        tree = cKDTree(points)
        crops = [{"input":points[tree.query_ball_point(b["center"],b["radius"])]} for b in boxes]
    options,uses = [],Counter()
    for box,scans in zip(boxes,crops,strict=True):
        main,branch = (index[i] for i in box["pipeIds"])
        tee = geometry(box,main,branch)
        p = pooled(scans)
        check = evidence(tee,p)
        if not check:
            continue
        witnesses = [n for n,q in scans.items() if evidence(tee,q)]
        if not witnesses:
            continue
        preview = p if len(p)<=3000 else np.random.default_rng(42).choice(p,3000,replace=False)
        check.update(witnesses=witnesses,pointsMM=np.rint((preview-tee["center"])*1000).astype(int).tolist())
        tee.update(teeCheck=check,blocks=[],stationsSeen=[n for n in witnesses if n!="input"],
                   support=sum(a["within"] for a in check["arms"]),
                   residual=max(a["median"] for a in check["arms"]))
        options.append((box,tee,main,branch))
        uses.update(box["pipeIds"])
    next_id = max(index)+1
    added = 0
    for box,tee,main,branch in options:
        if any(uses[i]>1 for i in box["pipeIds"]):
            continue
        insert(objects,box,tee,main,branch,next_id)
        next_id += 2
        added += 1
    return dict(checked=len(boxes),added=added,ambiguous=len(options)-added)
