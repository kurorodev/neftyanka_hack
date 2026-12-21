"""Separate wider pipe bands from nearby horizontal returns in registered scans."""
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

from planar import rectangles

PITCH = .10
TOL = .012


def band(g,points):
    """Short coaxial barrel with visible returns to the pipe radius on both sides."""
    axis = np.asarray(g["axis"])
    u = np.cross(axis,np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    d = points-g["center"]
    z,x,y = d@axis,d@u,d@np.cross(axis,u)
    r = np.hypot(x,y)-g["radius"]
    theta = np.arctan2(y,x)
    inside = (abs(z)<g["length"]/2)&(r>.02)&(r<.096)
    hist,edges = np.histogram(r[inside],np.arange(.016,.106,.004))
    peaks = find_peaks(hist,height=24,distance=3)[0]
    for k in sorted(peaks,key=lambda i:-hist[i]):
        offset = np.median(r[inside & (abs(r-edges[k]-.002)<.006)])
        mask = inside & (abs(r-offset)<.006)
        counts,steps = np.histogram(z[mask],np.arange(-.32,.331,.01))
        labels,n = ndimage.label(counts>=5)
        for group in range(1,n+1):
            ids = np.flatnonzero(labels==group)
            if len(ids)<3:
                continue
            lo,hi = steps[ids[0]],steps[ids[-1]+1]
            tube = abs(r)<.010
            if any(np.sum(tube & (abs(z-end-.04*side)<.03))<12 for end,side in ((lo,-1),(hi,1))):
                continue
            h = np.histogram2d(z[mask],theta[mask],(3,16),range=((lo,hi),(-np.pi,np.pi)))[0]
            if ((h>=2).sum(1)>=5).all():
                return dict(radius=float(g["radius"]+offset),start=float(lo),end=float(hi))


def check_band(g,scans,combined):
    candidate = band(g,combined)
    if not candidate:
        return
    matches = []
    for name,p in scans.items():
        fit = band(g,p)
        if fit and abs(fit["radius"]-candidate["radius"])<=.006 and all(
                abs(fit[k]-candidate[k])<=.02 for k in ("start","end")):
            matches.append(name)
    if matches:
        return dict(candidate,sources=matches)


def coverage(xy,level,z,positions):
    # At least five readings and spatial spread along both grid axes.
    hits = abs(z-level)<=TOL
    cells,idx,n = np.unique(xy[hits],axis=0,return_inverse=True,return_counts=True)
    good = n>=5
    for v in positions[hits].T:
        low,high = np.full(len(n),np.inf),np.full(len(n),-np.inf)
        np.minimum.at(low,idx.ravel(),v)
        np.maximum.at(high,idx.ravel(),v)
        good &= high-low>=.025
    return cells[good]


def patches(g,scans,basis,used):
    """Return observed horizontal levels. Their separation does not define slab thickness."""
    if abs(g["axis"][2])<.995 or abs(basis[2,2]-1.)>1e-6:
        return []
    center = np.asarray(g["center"])@basis
    sources = {}
    for name,points in scans.items():
        q = points@basis
        d = q-center
        r = np.linalg.norm(d[:,:2],axis=1)
        valid = ((abs(d[:,2])<g["length"]/2+.02)&(r<1.6)&(r>g["radius"]+.025))
        if valid.any():
            sources[name] = q[valid]
    if len(sources)<2:
        return []
    from site_pipes import pooled
    p = pooled(sources)
    xy = np.floor(p[:,:2]/PITCH).astype(int)
    z = p[:,2]
    edges = np.arange(center[2]-.35,center[2]+.36,.004)
    hist = np.histogram(z,edges)[0]
    peaks = find_peaks(ndimage.gaussian_filter1d(hist.astype(float),1.),distance=15,height=80)[0]
    candidates = []
    for i in sorted(peaks,key=lambda j:-hist[j])[:6]:
        level = edges[i]+.002
        for _ in range(2):
            close = z[abs(z-level)<TOL]
            if len(close)<300:
                break
            level = float(np.median(close))
        if len(close)<300:
            continue
        cells = coverage(xy,level,z,p[:,:2])
        if len(cells)<45:
            continue
        # Reject any square intersecting the pipe envelope or a previous patch.
        distance = np.maximum(abs((cells+.5)*PITCH-center[:2])-PITCH/2,0.)
        cells = cells[np.linalg.norm(distance,axis=1)>g["radius"]+.02]
        cells = np.array([c for c in cells if all(abs(level-h)>.035 for h in used.get(tuple(c),()))])
        if len(cells)<45:
            continue
        low = cells.min(0)
        mask = np.zeros(cells.max(0)-low+1,dtype=bool)
        mask[tuple((cells-low).T)] = True
        labels,_ = ndimage.label(mask)
        sizes = np.bincount(labels.ravel())
        mask &= sizes[labels]>=12
        if mask.sum()<45 or sizes[1:].max()<30:
            continue
        cells = np.argwhere(mask)+low
        dist = np.linalg.norm((cells+.5)*PITCH-center[:2],axis=1)
        if dist.min()>g["radius"]+.27 or dist.max()<1.15:
            continue
        def in_mask(q):
            ij = np.floor(q[:,:2]/PITCH).astype(int)-low
            ok = (abs(q[:,2]-level)<=TOL)&((ij>=0)&(ij<mask.shape)).all(1)
            ok[ok] = mask[tuple(ij[ok].T)]
            return ok
        support = p[in_mask(p)]
        residual = float(np.median(abs(support[:,2]-level)))
        if residual>.006:
            continue
        witnesses = []
        seen = np.zeros(mask.shape,dtype=int)
        for name,q in sources.items():
            local = q[in_mask(q)]
            if len(local)<80 or np.median(abs(local[:,2]-level))>.007:
                continue
            coords,freq = np.unique(np.floor(local[:,:2]/PITCH).astype(int)-low,axis=0,return_counts=True)
            indices = coords[freq>=3]
            if len(indices)>=15:
                witnesses.append(name)
                seen[tuple(indices.T)] += 1
        shared = int((seen>=2).sum())
        if len(witnesses)<2 or shared<8:
            continue
        dims = np.array(mask.shape)*PITCH
        mid = np.r_[low*PITCH+dims/2,level]
        fp = dict(axis=2,broad=True,neighbours=[],shape=list(mask.shape),
                  occupied=int(mask.sum()),rects=list(rectangles(mask)))
        item = dict(type="slab",method="joint-plane",basis=basis,center=basis@mid,
                    support=len(support),residual=residual,area=float(mask.sum()*PITCH**2),
                    footprint=fp,size=np.r_[dims,0.],stationsSeen=witnesses,blocks=[],
                    sharedCells=shared,nearPipes=g["pipeIds"])
        candidates.append((level,item,cells))
    pairs = [(a,b) for a in candidates for b in candidates if .12<=b[0]-a[0]<=.45
             and b[1]["area"]>=1.5 and min(b[1]["size"][:2])>=1.2]
    if pairs:
        chosen = max(pairs,key=lambda pair:sum(c[1]["area"] for c in pair))
    else:
        wide = [c for c in candidates if c[1]["area"]>=2. and min(c[1]["size"][:2])>=1.2]
        if not wide:
            return []
        chosen = [max(wide,key=lambda c:c[1]["area"])]
    for level,item,cells in chosen:
        for c in cells:
            used.setdefault(tuple(c),[]).append(level)
    return [c[1] for c in chosen]


def add_surfaces(parts,origin,basis,meta):
    """Expand only obstructed vertical joints. Never infer pipe continuity here."""
    from recap import catalog
    from site_pipes import ROOT, samples, pooled
    gaps = [g for o in parts for g in o.get("gapReviews",[])
            if g.get("pipeCheck",{}).get("reason")=="obstacle" and abs(g["axis"][2])>=.995]
    if not gaps:
        return
    index = {o["id"]:o for o in parts}
    observations = samples(catalog(ROOT)[0],origin,gaps,index,expanded=True)
    used = {}
    areas = []
    next_id = max(index)+1
    for g,scans in zip(gaps,observations,strict=True):
        planes = patches(g,scans,basis,used)
        if not planes:
            continue
        ids = []
        for o in planes:
            o["id"] = next_id
            parts.append(o)
            areas.append(o["area"])
            ids.append(next_id)
            next_id += 1
        check = g["pipeCheck"]
        check["surfaceIds"] = ids
        delta = pooled(scans)-g["center"]
        keep = (np.linalg.norm(delta[:,:2],axis=1)<1.65)&(abs(delta[:,2])<.52)
        preview = delta[keep]
        if len(preview)>6500:
            preview = np.random.default_rng(42).choice(preview,6500,replace=False)
        check["surroundingsMM"] = np.rint(preview*1000).astype(int).tolist()
    meta["jointPlanes"] = dict(checked=len(gaps),added=len(areas),area=round(sum(areas),3))
