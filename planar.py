"""Planar footprints in the aligned building frame, in metres."""
import numpy as np


def rectangles(mask):
    """Combine identical neighbouring row runs without bridging an empty cell."""
    active = {}
    for j in range(mask.shape[1]+1):
        runs = set()
        if j < mask.shape[1]:
            edges = np.flatnonzero(np.diff(np.r_[False, mask[:,j], False]))
            runs = {tuple(pair) for pair in edges.reshape(-1,2)}
        for left, right in sorted(active.keys()-runs):
            yield [int(left), active.pop((left,right)), int(right), j]
        for run in runs:
            active.setdefault(run, j)


def broad_surface(o, extent, main, fraction):
    return bool(main >= 4 and extent.min() >= 1.4 and o["residual"] <= .010
                and (fraction >= .5 or (main >= 20 and fraction >= .38)))


def outline(o, support, low, high, axis):
    from scipy import ndimage
    order = [(axis+1)%3,(axis+2)%3]
    extent = (high-low)[order]
    if not np.isfinite(extent).all() or extent.min() <= 0 or extent.max() > 10000:
        return
    pitch = np.clip(np.sqrt(6*extent.prod()/len(support)),.12,.22)
    shape = np.maximum(1, np.ceil(extent/pitch).astype(int))
    if shape.prod() > 2000000:
        return
    uv = (support[:,order]-low[order])/extent
    bins = np.clip(np.floor(uv*shape).astype(int),0,shape-1)
    mask = np.zeros(shape,bool)
    mask[tuple(bins.T)] = True
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask &= sizes[labels] >= 4
    if not mask.any():
        return
    occupied = int(mask.sum())
    area = float(extent.prod()*mask.mean())
    o["center"] = o["basis"] @ ((low+high)/2)
    o["size"] = high-low
    o["area"] = area
    main = float(extent.prod()*sizes.max()/mask.size)
    broad = broad_surface(o,extent,main,mask.mean())
    o["footprint"] = dict(axis=axis, shape=shape.tolist(), occupied=occupied,
                          rects=list(rectangles(mask)), broad=bool(broad), neighbours=[])
    return broad


def footprint_mask(fp):
    rows, cols = fp["shape"]
    if min(rows,cols) <= 0 or rows*cols > 2000000:
        raise ValueError("Invalid plane grid")
    mask = np.zeros((rows,cols), bool)
    for a,b,c,d in fp["rects"]:
        if not (0 <= a < c <= rows and 0 <= b < d <= cols):
            raise ValueError("Invalid plane rectangle")
        mask[a:c,b:d] = True
    if mask.sum() != fp["occupied"] or not mask.any():
        raise ValueError("Incorrect plane coverage")
    return mask


def triangles(o):
    """Weld cell corners so adjacent triangles share the same vertex indices."""
    if "disk" in o:
        disk = o["disk"]
        n = disk["segments"]
        k = np.arange(n)
        t = 2*np.pi*k/n
        xy = disk["offset"]+disk["radius"]*np.c_[np.cos(t),np.sin(t)]
        vertices = np.vstack([disk["offset"],xy])
        faces = np.column_stack([np.zeros(n,int),k+1,(k+1)%n+1])
        return np.column_stack([vertices,np.zeros(n+1)]),faces
    fp = o["footprint"]
    i,j = np.nonzero(footprint_mask(fp))
    stride = fp["shape"][1]+1
    corners = (i*stride+j)[:,None]+[0,stride,stride+1,1]
    keys, inverse = np.unique(corners.ravel(), return_inverse=True)
    uv = np.column_stack(divmod(keys,stride))/fp["shape"]-.5
    k = fp["axis"]
    xy = uv*np.asarray(o["size"])[[(k+1)%3,(k+2)%3]]
    faces = inverse.reshape(-1,4)[:,[0,1,2,0,2,3]].reshape(-1,3)
    height = np.zeros(len(xy))
    if "offsetsMM" in fp:
        levels = np.asarray(fp["offsetsMM"],dtype=float)
        if levels.shape!=(len(i),4) or not np.isfinite(levels).all():
            raise ValueError("Invalid measured levels")
        height[inverse.ravel()] = levels.ravel()*.001
        if not np.allclose(height[inverse.ravel()],levels.ravel()*.001,atol=1e-8):
            raise ValueError("Discontinuous grid corners")
    return np.column_stack([xy,height]), faces


def junction(a, b):
    # Shared length is counted in 20 cm bins containing observations
    # from both patches close to their theoretical intersection line.
    i, j = a["axis"], b["axis"]
    # The search band includes multiple rows of samples. Reject surfaces
    # that cannot physically meet within the allowed edge adjustment.
    for src,dst in ((a,b),(b,a)):
        axis = dst["axis"]
        if not src["low"][axis]-.10 <= dst["level"] <= src["high"][axis]+.10:
            return 0
    k = 3-i-j
    def near(p, other):
        t = p["points"]
        match = abs(t[:,other["axis"]]-other["level"]) <= .16
        bins, counts = np.unique(np.floor(t[match,k]/.20).astype(int),return_counts=True)
        return bins[counts>=2]
    common = np.intersect1d(near(a,b),near(b,a))
    if len(common)<5:
        return 0
    runs = np.split(common, np.flatnonzero(np.diff(common)>1)+1)
    if max(map(len,runs)) < 3:
        return 0
    return len(common)*.20


def trace_planes(objects):
    candidates = []
    for o in objects:
        support = o.pop("_patch",None)
        if support is None:
            continue
        axis = int(np.argmin(o["size"]))
        level = float((o["center"] @ o["basis"])[axis])
        low, high = np.percentile(support,[.15,99.85],axis=0)
        low[axis] = high[axis] = level
        if outline(o,support,low,high,axis):
            candidates.append(dict(item=o,points=support,level=level,axis=axis,low=low,high=high))
    links = []
    for idx, a in enumerate(candidates):
        for b in candidates[idx+1:]:
            if b["axis"] == a["axis"]:
                continue
            length = junction(a,b)
            if not length:
                continue
            links.append((a,b,length))
            for src,dst in ((a,b),(b,a)):
                # Snap at most one tenth of a metre from the original edge.
                k = dst["axis"]
                for key in ("low","high"):
                    diff = abs(src[key][k]-dst["level"])
                    if diff <= .10:
                        snaps = src.setdefault("snaps",{})
                        snaps[key,k] = min(snaps.get((key,k), (np.inf,0)), (diff,dst["level"]))
    for p in candidates:
        if "snaps" in p:
            for (key,k),(_,value) in p["snaps"].items():
                p[key][k] = value
            outline(p["item"],p["points"],p["low"],p["high"],p["axis"])
    for a,b,length in links:
        # A closer parallel plane may have won the same edge.
        if any(not src["low"][dst["axis"]] <= dst["level"] <= src["high"][dst["axis"]]
               for src,dst in ((a,b),(b,a))):
            continue
        if all(p["item"]["footprint"]["broad"] for p in (a,b)):
            for src,dst in ((a,b),(b,a)):
                src["item"]["footprint"]["neighbours"].append(dict(id=dst["item"]["id"],shared=length))


def is_panel(o):
    fp = o.get("footprint",{})
    if o.get("method")=="survey-grid":
        check = o.get("tileCheck",{})
        n = fp.get("occupied",0)
        return (n>=12 and len(fp.get("offsetsMM",[]))==n and check.get("points",0)>=12
                and max(6,.38*n)<=check.get("checkedCells",0)<=n and check.get("median",1.)<=.011
                and ((o.get("type")=="slab" and fp.get("axis")==2)
                     or (o.get("type")=="wall" and fp.get("axis") in (0,1))))
    if o.get("method") in ("level-grid","wall-grid"):
        check = o.get("levelCheck",{})
        n = fp.get("occupied",0)
        extra = o.get("denseCheck",{})
        added = extra.get("added",0)
        if extra and (o["method"]!="wall-grid" or not 0<added<n or
                      len(set(extra.get("stations",[])))<2 or extra.get("support",0)<10*added):
            return False
        n -= added
        wall = o["method"]=="wall-grid"
        matches = (o.get("type")=="wall" and fp.get("axis") in (0,1) if wall
                   else o.get("type")=="slab" and fp.get("axis")==2)
        coarse = wall or not check.get("multiScan") or fp.get("pitch")==.20
        return (matches and n>=(50 if coarse else 200)
                and .55*n<=check.get("checkedCells",0)<=n
                and check.get("median",1.)<=.008
                and (check.get("multiScan") is False or
                     (len(set(o.get("stationsSeen",[])))>=2 and o.get("sharedCells",0)>=max(20,.1*n))))
    if o.get("method")=="joint-plane":
        return (o.get("type")=="slab" and fp.get("axis")==2 and fp.get("occupied",0)>=45
                and len(set(o.get("stationsSeen",[])))>=2 and o.get("sharedCells",0)>=8)
    if o.get("shellId") is not None:
        return o.get("type")=="slab" and fp.get("axis")==2 and fp.get("broad",False)
    return bool(fp.get("neighbours"))
