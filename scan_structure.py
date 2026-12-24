"""An explicitly inferred, spatially connected assembly fitted in the scan frame."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from planar import rectangles


def member(role,axis,center,size,**info):
    return dict(role=role,k=axis,c=np.asarray(center,float),s=np.asarray(size,float),**info)


def spans(t,step=.20,gap=.85):
    # A missing interval is accepted only between two observed runs.
    if len(t)<30:
        return
    hist,edges = np.histogram(t,bins=max(1,int(np.ceil(np.ptp(t)/step))))
    live = np.flatnonzero(hist>=2)
    if not len(live):
        return
    for group in np.split(live,np.flatnonzero(np.diff(live)>1+int(gap/step))+1):
        a,b = group[0],group[-1]+1
        if b-a<6 or len(group)<.69*(b-a):
            continue
        yield edges[a],edges[b],len(group)/(b-a)


def traces(q,axis):
    """Vote for long occupied axes using unique voxels, never raw point density."""
    order = [(axis+1)%3,(axis+2)%3,axis]
    p = q[:,order]
    ijk = np.floor(p/[.08,.08,.15]).astype(int)
    low = ijk.min(0)
    ijk -= low
    shape = ijk.max(0)+1
    key = np.ravel_multi_index(ijk.T,shape)
    ijk = ijk[np.unique(key,return_index=True)[1]]
    hist = np.zeros(shape[:2],dtype="f4")
    np.add.at(hist,tuple(ijk[:,:2].T),1)
    score = ndimage.gaussian_filter(hist,.98)
    seeds = np.argwhere((score>=4)&(ndimage.maximum_filter(score,5)==score))
    tree = cKDTree(p[:,:2])
    for cell in sorted(seeds,key=lambda c:-score[tuple(c)])[:120]:
        xy = (cell+low[:2]+.5)*.08
        near = p[tree.query_ball_point(xy,.175,p=np.inf)]
        for u,v,ratio in spans(near[:,2]):
            sub = near[(near[:,2]>=u)&(near[:,2]<=v)]
            if v-u<(1.75 if axis==2 else 1.45) or len(sub)<55:
                continue
            # A broad plane appears in many parallel strips. Require a local ridge.
            ring = p[tree.query_ball_point(xy,.46,p=np.inf)]
            ring = ring[(ring[:,2]>u)&(ring[:,2]<v)]
            delta = abs(ring[:,:2]-xy)
            def extent(mask):
                return len(np.unique(np.floor(ring[mask,2]/.15)))
            core = extent((delta<.13).all(1))
            if core<.64*(v-u)/.15:
                continue
            if any(sum(extent((delta[:,1-j]<.105)&(abs(ring[:,j]-xy[j]-s)<.09))
                       for s in (-.35,.35))>1.55*core for j in (0,1)):
                continue
            a,b = np.quantile(sub[:,:2],[.07,.93],axis=0)
            center = np.r_[(a+b)/2,(u+v)/2]
            size = np.r_[np.clip(b-a,.09,.26),v-u]
            yield member("support" if axis==2 else "girder",axis,
                         center[np.argsort(order)],size[np.argsort(order)],fraction=ratio)


def pipe_runs(q,basis,objects):
    """Follow fitted cylinders past cropped tile ends using axial and angular evidence."""
    result = []
    for axis in range(3):
        uv = [k for k in range(3) if k!=axis]
        tree = cKDTree(q[:,uv])
        for o in objects:
            if o["type"]!="pipe" or abs(np.asarray(o["axis"])@basis[:,axis])<.99995:
                continue
            c = np.array(o["center"])@basis
            r = float(o["radius"])
            tol = min(.032,.16*r)
            ids = tree.query_ball_point(c[uv],r+tol)
            delta = q[ids][:,uv]-c[uv]
            keep = abs(np.linalg.norm(delta,axis=1)-r)<tol
            t = q[ids,axis][keep]
            a,b = c[axis]+np.array([-.5,.5])*o["length"]
            if len(t):
                angles = np.arctan2(*delta[keep].T)
                # Independent occupied angular sectors in every 25 cm interval.
                cells = np.unique(np.floor(np.c_[t/.25,angles/.42]).astype(int),axis=0)
                bins,n = np.unique(cells[:,0],return_counts=True)
                positions = bins[n>=3]
                if len(positions):
                    for band in np.split(positions,np.flatnonzero(np.diff(positions)>6)+1):
                        lo,hi = band[0]*.25,(band[-1]+1)*.25
                        if lo>b+.12 or hi<a-.12 or len(band)*.25<.65*(hi-lo):
                            continue
                        a,b = min(a,lo),max(b,hi)
            c[axis] = (a+b)/2
            s = np.full(3,r*2)
            s[axis] = b-a
            result.append(member("pipe",axis,c,s,radius=r,source=[o["id"]]))
    return result


def plates(q,layout):
    """Merge neighbouring observations per elevation. Keep separated islands distinct."""
    levels = []
    for p in (layout or {}).get("parts",[]):
        if p["role"]!="deck" or min(p["size"][:2])<.58:
            continue
        level = p["center"][2]+p["size"][2]/2
        if any(abs(h-level)<.085 for h in levels):
            continue
        levels.append(level)
        if len(levels)>16:
            break
        pts = q[abs(q[:,2]-level)<.036,:2]
        if len(pts)<100:
            continue
        pitch = .25
        cells = np.floor(pts/pitch).astype(int)
        low = cells.min(0)-4
        cells -= low
        grid = np.zeros(cells.max(0)+5,int)
        np.add.at(grid,tuple(cells.T),1)
        mask = grid>=3
        closed = ndimage.binary_closing(mask,structure=np.ones((4,4)))
        smooth = ndimage.binary_opening(closed,structure=np.ones((3,3)))
        labels,_ = ndimage.label(smooth)
        for i,region in enumerate(ndimage.find_objects(labels),1):
            area = labels[region]==i
            if area.sum()<20 or (area&mask[region]).sum()<.42*area.sum():
                continue
            # Keep large openings and steps in the outline, remove edge chatter.
            if area.mean()>.87 and not (ndimage.binary_fill_holes(area)&~area).any():
                area[:] = True
            origin = low+[s.start for s in region]
            for a,b,c,d in rectangles(area):
                mid = (origin+np.array([a+c,b+d])/2)*pitch
                yield member("deck",2,np.r_[mid,level-.06],[(c-a)*pitch,(d-b)*pitch,.12],
                             source=[p["id"]])


def overlaps(a,b):
    k = a["k"]
    delta = abs(a["c"]-b["c"])
    if k!=b["k"] or delta[k]>(a["s"][k]+b["s"][k])/2+(.20 if a["role"]!="pipe" else min(1.7,.45*min(a["s"][k],b["s"][k]))):
        return False
    uv = [i for i in range(3) if i!=k]
    if a["role"]==b["role"]=="pipe":
        return np.linalg.norm(delta[uv])<.065 and abs(a["radius"]-b["radius"])<.025
    return np.linalg.norm(delta[uv])<max(.43,b.get("radius",0.)+.21)


def consolidate(lines):
    kept = []
    for a in sorted(lines,key=lambda p:(p["role"]!="pipe",-p["s"][p["k"]])):
        k = a["k"]
        for b in kept:
            if not overlaps(a,b):
                continue
            offset = a["c"]-b["c"]
            if a["role"]==b["role"] and np.linalg.norm(np.delete(offset,k))<.15:
                lo = min(p["c"][k]-p["s"][k]/2 for p in (a,b))
                hi = max(p["c"][k]+p["s"][k]/2 for p in (a,b))
                b["c"][k],b["s"][k] = (lo+hi)/2,hi-lo
                if "source" in b:
                    b["source"].extend(a["source"])
            break
        else:
            kept.append(a)
    return kept


def join_ends(parts):
    # Extend a beam only up to the nearest crossing solid. Exclude pipe-to-pipe
    # joints: a collision cannot establish a network connection.
    for a in parts:
        k = a["k"]
        if a["role"] not in ("support","girder"):
            continue
        for sign in (-1,1):
            tip = a["c"][k]+sign*a["s"][k]/2
            distances = []
            for b in parts:
                if b is a or b["role"] in ("tread","base","vessel") or (b["k"]==k and b["role"]!="deck"):
                    continue
                gap = sign*(b["c"][k]-tip)-b["s"][k]/2
                if not 0<gap<=min(.65,.27*a["s"][k]):
                    continue
                delta = abs(a["c"]-b["c"])-(a["s"]+b["s"])/2
                delta[k] = -1
                if max(delta)<-.012:
                    distances.append(gap)
            if distances:
                d = min(distances)+.006
                a["c"][k] += sign*d/2
                a["s"][k] += d
                a["extension"] = a.get("extension",0.)+d


def seat_columns(parts,slabs):
    """Bridge a short gap to a measured plate, with a foot for a partially scanned edge."""
    bases = []
    for p in parts:
        if p["role"]!="support":
            continue
        foot = p["c"][2]-p["s"][2]/2
        options = []
        for plate in slabs:
            z = plate["c"][2]+plate["s"][2]/2
            overhang = max(abs(p["c"][:2]-plate["c"][:2])-plate["s"][:2]/2)
            if -.08<=foot-z<=min(.85,.34*p["s"][2]) and overhang<.21:
                options.append((max(0.,foot-z)+max(overhang,0.),z))
        if not options:
            continue
        z = min(options)[1]
        delta = foot-z+.005
        p["s"][2] += delta
        p["c"][2] -= delta/2
        p["baseOffset"] = delta
        bases.append(member("base",2,np.r_[p["c"][:2],z+.035],[.46,.46,.075]))
    return bases


def treads(layout,basis):
    # The riser boxes meet the previous measured tread. No missing slots inserted.
    if not layout:
        return
    index = {p["id"]:p for p in layout["parts"]}
    for flight in layout["stairs"]:
        steps = [index[i] for i in flight["parts"]]
        local = np.array([s["center"]@basis for s in steps])
        axis = flight["axis"]
        edges = (local[1:,axis]+local[:-1,axis])/2
        delta = flight["sign"]*flight["run"]/2
        edges = np.r_[local[0,axis]-delta,edges,local[-1,axis]+delta]
        for j,s in enumerate(steps):
            z = local[j,2]+s["size"][2]/2
            height = local[j,2]-local[j-1,2] if j else flight["rise"]
            center = local[j].copy()
            center[axis] = (edges[j]+edges[j+1])/2
            center[2] = z-height/2
            size = np.array(s["size"])
            size[axis] = abs(edges[j]-edges[j+1])+.012
            size[2] = height
            yield member("tread",2,center,size,source=[s["id"]])


def over_plate(a,slabs):
    if a["role"]!="girder":
        return False
    k = a["k"]
    # Don't reclassify parallel floor strips as long members.
    for slab in slabs:
        if abs(a["c"][2]-slab["c"][2]-.06)>.09:
            continue
        if abs(a["c"][1-k]-slab["c"][1-k])>slab["s"][1-k]/2+.45:
            continue
        if abs(a["c"][k]-slab["c"][k])<(a["s"][k]+slab["s"][k])/2:
            return True
    return False


def pipe_seats(parts):
    """Short inferred pads only where a pipe passes directly over a crossbeam."""
    beams = [b for b in parts if b["role"]=="girder"]
    for a in parts:
        if a["role"]!="pipe" or a["k"]==2:
            continue
        k = a["k"]
        bottom = a["c"][2]-a["radius"]
        for b in beams:
            if b["k"]==k:
                continue
            offset = abs(a["c"]-b["c"])
            if offset[k]>a["s"][k]/2-.09 or offset[1-k]>b["s"][1-k]/2-.08:
                continue
            z = b["c"][2]+b["s"][2]/2
            if .005<bottom-z<min(.20,a["radius"]):
                center = a["c"].copy()
                center[k] = b["c"][k]
                center[2] = (bottom+z)/2
                width = min(.26,2*a["radius"])
                yield member("base",2,center,[width,width,bottom-z+.004],source=a["source"])


def enclosures(objects,layout,basis,slabs):
    """Only close a broad cylinder at a nearby deck on its measured side."""
    for o in objects:
        if o["type"]!="shell" or o["sweep"]<np.pi/2 or abs(o["axis"]@basis[:,2])<.99995:
            continue
        c = np.array(o["center"])@basis
        start = np.array(o["startDir"])@basis
        radius = o["radius"]
        direction = np.sign(o["axis"]@basis[:,2])
        for slab in slabs:
            if abs(slab["c"][2]-c[2])>o["length"]/2:
                continue
            delta = c[:2]-slab["c"][:2]
            to_face = np.clip(delta,-slab["s"][:2]/2,slab["s"][:2]/2)-delta
            angle = np.arctan2(direction*(start[0]*to_face[1]-start[1]*to_face[0]),start[:2]@to_face)%(2*np.pi)
            gap = np.linalg.norm(to_face)-radius
            if angle>o["sweep"] or not -.14<gap<.12:
                continue
            if gap>0:
                k = np.argmax(abs(to_face))
                shift = (gap+.005)*np.linalg.norm(to_face)/abs(to_face[k])
                slab["s"][k] += shift
                slab["c"][k] -= np.sign(to_face[k])*shift/2
                slab["extension"] = shift
            yield member("vessel",2,c,[2*radius,2*radius,o["length"]],radius=radius,
                         source=[o["id"]],observedArc=o["sweep"])
            break
    for p in (layout or {}).get("parts",[]):
        if p["role"]!="panel" or min(p["size"][:2])<1.15 or p["occupied"]<.60*np.prod(p["shape"]):
            continue
        frame = abs(basis.T@p["basis"])
        size = frame@np.r_[p["size"][:2],.10]
        c = p["center"]@basis
        bottom = c[2]-size[2]/2
        below = [s["c"][2]+s["s"][2]/2 for s in slabs
                 if max(abs(s["c"][:2]-c[:2])-(s["s"][:2]+size[:2])/2)<0
                 and 0<bottom-s["c"][2]-s["s"][2]/2<.48]
        if below:
            gap = bottom-max(below)
            c[2] -= gap/2
            size[2] += gap
        yield member("panel",2,c,size,source=[p["id"]])


def connected(parts):
    """Direct geometric contacts only, including the actual radius of a pipe."""
    c = np.array([a["c"] for a in parts])
    half = np.array([a["s"] for a in parts])/2
    adj = np.zeros((len(parts),len(parts)),bool)
    for i,a in enumerate(parts):
        dist = abs(c-c[i])
        hits = np.flatnonzero((dist<=half+half[i]+1.e-7).all(1))
        for j in hits[hits>i]:
            b = parts[j]
            if np.count_nonzero(half[i]+half[j]-dist[j]>.001)<2:
                continue
            if "radius" in a and "radius" in b:
                continue
            tube,other = (a,b) if "radius" in a else (b,a)
            if "radius" in tube:
                gap = np.maximum(0,dist[j]-other["s"]/2)
                gap[tube["k"]] = 0
                if np.linalg.norm(gap)>tube["radius"]+1.e-7:
                    continue
            adj[i,j] = adj[j,i] = True
    count,labels = connected_components(adj,directed=False)
    groups = []
    for i in range(count):
        ids = np.flatnonzero(labels==i)
        group = [parts[j] for j in ids]
        if sum(o["role"]=="support" for o in group)<2 or not any(o["role"]=="girder" for o in group):
            continue
        groups.append((sum(o["s"][o["k"]] for o in group),group,int(adj[ids].sum()//2)))
    if groups:
        return max(groups,key=lambda g:g[0])[1:]


def structure(points,basis,objects,layout=None):
    if len(points)<10000:
        return
    basis = np.asarray(basis)
    q = points@basis
    if np.max(np.ptp(q,axis=0))>350:
        return
    if len(q)>520000:
        q = q[np.random.default_rng(59).choice(len(q),520000,replace=False)]
    slabs = list(plates(q,layout))
    lines = pipe_runs(q,basis,objects)
    for k in (0,1,2):
        lines.extend(traces(q,k))
    members = [p for p in consolidate(lines) if not over_plate(p,slabs)]
    panels = list(enclosures(objects,layout,basis,slabs))
    parts = members+slabs+panels+seat_columns(members,slabs)+list(treads(layout,basis))
    if not parts or len(parts)>900:
        return
    join_ends(parts)
    parts.extend(list(pipe_seats(parts)))
    if len(parts)>1000:
        return
    result = connected(parts)
    if not result:
        return
    group,contacts = result
    if len(group)<6 or not any(p["role"] in ("pipe","deck") for p in group):
        return
    for i,p in enumerate(group,1):
        k = p.pop("k")
        order = [(k+1)%3,(k+2)%3,k]
        p.update(id=f"U{i}",basis=basis[:,order],center=basis@p.pop("c"),size=p.pop("s")[order])
    return dict(method="scan-structure",inferred=True,parts=group,contacts=contacts,
                excluded=len(parts)-len(group))
