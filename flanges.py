"""Observed outer rims of possible flanged assemblies between free pipe ends."""
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter1d, label
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from site_pipes import box, file_samples, pooled, samples


CSV_COLUMNS = ["Парный обод ID", "Трубы у ободов ID", "Источники пары ободов",
               "Ободы корпуса ID", "Корпус ID", "Контроль корпуса в допуске 8 мм", "Контроль корпуса всего"]


def csv_fields(o):
    if "bodyCheck" in o:
        body = o["bodyCheck"]
        return ["","","",", ".join(map(str,body["rims"])),o["id"],body["within"],body["tested"]]
    check = o.get("rimCheck")
    if not check:
        return [""]*len(CSV_COLUMNS)
    return [check["partner"], ", ".join(map(str,check["pipes"])), ", ".join(check["witnesses"]),
            "",check.get("housing",""),"",""]


def candidates(objects):
    pipes = [p for p in objects if p["type"]=="pipe" and "pipeIds" not in p]
    if len(pipes)<2:
        return
    busy = {(i,e) for o in objects if "pipeIds" in o for i,e in zip(o["pipeIds"],o["ends"])}
    busy.update((p["id"],c["end"]) for p in pipes for c in p.get("contacts",[]))
    for o in objects:
        if "rimCheck" in o:
            check = o["rimCheck"]
            busy.update(zip(check["pipes"],check["ends"]))
    axes = np.array([p["axis"] for p in pipes])
    centers = np.array([p["center"] for p in pipes])
    radii = np.array([p["radius"] for p in pipes])
    half = np.array([p["length"]/2 for p in pipes])
    for i,p in enumerate(pipes):
        u = axes[i]
        delta = centers-centers[i]
        t = delta@u
        gap = abs(t)-half-half[i]
        off = np.linalg.norm(delta-np.outer(t,u),axis=1)
        same = (abs(axes@u)>.9997)&(abs(radii-radii[i])<.08*radii[i])
        for j in np.flatnonzero(same&(gap>.025)&(gap<2)&(off<.025)):
            if j<=i:
                continue
            side = int(np.sign(t[j]))
            other = -int(np.sign(axes[j]@u))*side
            if (p["id"],side) in busy or (pipes[j]["id"],other) in busy:
                continue
            start = centers[i]+side*u*half[i]
            end = centers[j]+other*axes[j]*half[j]
            yield dict(pipeIds=[p["id"],pipes[j]["id"]],ends=[side,other],center=(start+end)/2,
                       axis=side*u,radius=(radii[i]+radii[j])/2,length=gap[j])


def coordinates(g,points):
    x,y,z = ((points-g["center"])@box(g)["basis"]).T
    return z,np.hypot(x,y)-g["radius"],np.arctan2(y,x)


def arc(theta):
    # Choose the longest continuous set of populated bins, including across ±pi.
    n = 36
    counts = np.histogram(theta,n,(-np.pi,np.pi))[0]
    occupied = counts>=3
    runs,num = label(np.tile(occupied,2))
    if not num:
        return
    longest = np.flatnonzero(runs==1+np.bincount(runs)[1:].argmax())
    if len(longest)<10:
        return
    phase = (longest[0]%n)*2*np.pi/n-np.pi
    angles = (theta-phase)%(2*np.pi)
    lo,hi = np.quantile(angles[angles<min(n,len(longest))*2*np.pi/n],[.01,.99])
    if hi-lo>=np.pi/2:
        return phase+lo,hi-lo


def evidence(coords,lo,hi,excess,start,sweep):
    z,r,t = coords
    a = (t-start)%(2*np.pi)
    on = (a<=sweep)&(z>=lo)&(z<=hi)&(abs(r-excess)<=.008)
    if on.sum()<60:
        return
    hist = np.histogram2d(z[on],a[on],(3,8),((lo,hi),(0,sweep)))[0]
    if (hist>0).sum(1).min()<5 or hist.sum(1).min()<10:
        return
    # Reject broad shelves, through cylinders and surfaces without an annular step.
    mid = (z>lo+.008)&(z<hi-.008)
    outside = mid&(r>excess+.012)&(r<excess+.045)
    if outside.sum()>.15*(mid&on).sum():
        return
    faces = []
    for edge,sign in ((lo,-1),(hi,1)):
        hub = (abs(z-edge-.05*sign)<.035)&(r>-.016)&(r<min(.024,excess/2))
        if hub.sum()<20:
            return
        face = (abs(z-edge)<.013)&(r>.012)&(r<excess-.008)&(a<=sweep)
        bins = np.histogram2d(r[face],a[face],(2,8),((.012,excess-.008),(0,sweep)))[0]
        if (bins>0).sum(1).min()>=3:
            faces.append(int(face.sum()))
    if max(faces,default=0)<25:
        return
    return on


def rims(g,coords):
    z,r,t = coords
    keep = abs(z)<g["length"]/2
    h,edges = np.histogram(r[keep],np.arange(.017,.18,.003))
    peaks = find_peaks(gaussian_filter1d(h.astype(float),1),height=12,prominence=6,distance=4)[0]
    for k in peaks:
        peak = (edges[k]+edges[k+1])/2
        if peak<.035:
            continue
        band = keep&(abs(r-peak)<.008)
        counts,steps = np.histogram(z[band],np.arange(-1.,1.02,.01))
        regions,n = label(counts>=6)
        for i in range(1,n+1):
            ids = np.flatnonzero(regions==i)
            if not 3<=len(ids)<=14:
                continue
            match = band&(z>=steps[ids[0]])&(z<steps[ids[-1]+1])
            if match.sum()<60:
                continue
            lo,hi = np.quantile(z[match],[.015,.985])
            excess = np.median(r[match])
            visible = arc(t[match])
            if hi-lo<.025 or not visible:
                continue
            start,sweep = visible
            spec = lo,hi,excess,start,sweep
            on = evidence(coords,*spec)
            if on is None:
                continue
            mid = (lo+hi)/2
            diff = abs(np.median(r[on&(z<mid)])-np.median(r[on&(z>=mid)]))
            residual = np.median(abs(r[on]-excess))
            if diff>.006 or residual>.004:
                continue
            u,v,_ = box(g)["basis"].T
            grid = np.histogram2d(z[on],(t[on]-start)%(2*np.pi),(10,24),((lo,hi),(0,sweep)))[0]
            yield spec,dict(type="shell",method="flange-rim",axis=g["axis"],center=g["center"]+mid*g["axis"],
                            startDir=u*np.cos(start)+v*np.sin(start),sweep=sweep,length=hi-lo,
                            radius=g["radius"]+excess,halfRadiusDelta=diff,residual=residual,
                            support=int(on.sum()),grid=grid.astype(int).tolist(),blocks=[],
                            orientation="horizontal" if abs(g["axis"][2])<.7 else "vertical")


def pair(g,scans):
    p = pooled(scans)
    options = []
    for (a,left),(b,right) in combinations(sorted(rims(g,coordinates(g,p)),key=lambda x:x[0]),2):
        if b[0]-a[1]<.06 or abs(a[2]-b[2])>.012 or abs(left["length"]-right["length"])>.03:
            continue
        if max(a[0]+g["length"]/2,g["length"]/2-b[1])>.15:
            continue
        witnesses = []
        for name,q in scans.items():
            coords = coordinates(g,q)
            if all(evidence(coords,*spec) is not None for spec in (a,b)):
                witnesses.append(name)
        if witnesses:
            options.append((left,right,witnesses))
    if len(options)!=1:
        return
    left,right,witnesses = options[0]
    preview = p if len(p)<=6000 else np.random.default_rng(42).choice(p,6000,replace=False)
    for o in (left,right):
        o["stationsSeen"] = [s for s in witnesses if s!="input"]
        o["rimCheck"] = dict(pipes=g["pipeIds"],ends=g["ends"],witnesses=witnesses)
    left["rimCheck"]["pointsMM"] = np.rint((preview-left["center"])*1000).astype(int).tolist()
    return left,right


def internal_gaps(objects,points,tree):
    """Propose cuts only in isolated runs with a dense scan on either side of a void."""
    protected = {i for o in objects for link in [o,*o.get("gapReviews",[])]
                 for i in link.get("pipeIds",[])}
    protected.update(i for o in objects for i in o.get("rimCheck",{}).get("pipes",[]))
    for p in objects:
        if (p["type"]!="pipe" or p["id"] in protected or "pipeIds" in p or
                p.get("contacts") or p["length"]<1.1):
            continue
        half = p["length"]/2
        q = points[tree.query_ball_point(p["center"],np.hypot(half,p["radius"]+.005))]
        z,r,_ = coordinates(p,q)
        tight = (abs(r)<.004)&(abs(z)<half)
        counts,edges = np.histogram(z[tight],np.arange(-half,half+.02,.02))
        bands = np.flatnonzero(counts>=4)
        for i,j in zip(bands[:-1],bands[1:]):
            if not 10<=j-i<=98:
                continue
            lo,hi = edges[i],edges[j+1]
            if min(half+lo,half-hi)<.45:
                continue
            sides = [(z<lo)&(z>lo-.10), (z>hi)&(z<hi+.10)]
            if min((side&tight).sum() for side in sides)<40:
                continue
            if (tight&(z>lo+.04)&(z<hi-.04)).sum()>10:
                continue
            spans = [(-half,lo),(hi,half)]
            ends = []
            for a,b in spans:
                keep = (z>=a)&(z<=b)&(abs(r)<.008)
                ends.append(dict(center=p["center"]+np.asarray(p["axis"])*(a+b)/2,length=b-a,
                                 support=int(keep.sum()),residual=np.median(abs(r[keep]))))
            yield dict(pipeIds=[p["id"],p["id"]],ends=[1,-1],axis=np.asarray(p["axis"]),
                       center=p["center"]+np.asarray(p["axis"])*(lo+hi)/2,
                       radius=p["radius"],length=hi-lo,split=ends)


def recover(objects,origin,*,stations=None,cloud=None,units="m",points=None):
    gaps = list(candidates(objects))
    if points is not None and stations is None and (gaps or any(
            p["type"]=="pipe" and p["length"]>=1.1 for p in objects)):
        tree = cKDTree(points)
        gaps.extend(internal_gaps(objects,points,tree))
    if not gaps:
        return
    index = {o["id"]:o for o in objects}
    boxes = [dict(g,radius=g["radius"]+.085,length=g["length"]+.30) for g in gaps]
    if stations is not None:
        crops = samples(stations,origin,boxes,index)
    elif cloud is not None:
        crops = file_samples(cloud,units,origin,boxes)
    else:
        crops = [{"input":points[tree.query_ball_point(b["center"],np.linalg.norm(box(b)["size"]/2))]}
                 for b in boxes]
    options,uses = [],Counter()
    for g,scans in zip(gaps,crops,strict=True):
        if "split" in g:
            # The full-resolution cloud can disprove a gap in the preview.
            z,r,_ = coordinates(g,pooled(scans))
            if ((abs(r)<.004)&(abs(z)<g["length"]/2-.04)).sum()>10:
                continue
        result = pair(g,scans)
        if result:
            ports = list(zip(g["pipeIds"],g["ends"]))
            uses.update(ports)
            options.append((ports,result,g,scans))
    next_id = max(index)+1
    added = 0
    splits = 0
    from housing import fit
    bodies = []
    for ports,(left,right),g,scans in options:
        if any(uses[port]>1 for port in ports):
            continue
        if "split" in g:
            run = index[g["pipeIds"][0]]
            for key in ("scanCheck","endCheck"):
                run.pop(key,None)
            other = dict(run,id=next_id,splitFrom=run["id"])
            run.update(g["split"][0])
            other.update(g["split"][1])
            objects.append(other)
            for rim in (left,right):
                rim["rimCheck"]["pipes"] = [run["id"],next_id]
            next_id += 1
            splits += 1
        left["id"],right["id"] = next_id,next_id+1
        left["rimCheck"]["partner"],right["rimCheck"]["partner"] = right["id"],left["id"]
        objects.extend((left,right))
        next_id += 2
        added += 2
        body = fit(left,right,scans)
        if body:
            bodies.append((left,right,body))
    # Keep rim IDs stable when a housing is found.
    for left,right,body in bodies:
        body["id"] = next_id
        for rim in (left,right):
            rim["rimCheck"]["housing"] = next_id
        objects.append(body)
        next_id += 1
    return dict(checked=len(gaps),added=added,housings=len(bodies),splits=splits,ambiguous=len(options)-added//2)
