"""Local measured pipe runs and a separate, explicitly inferred steel frame."""
import numpy as np
from scipy.spatial import cKDTree


def crosses(a,b):
    # Reject even partial overlaps with an existing run, especially a trimmed elbow end.
    if abs(a["axis"]@b["axis"])<.995:
        return False
    d = a["center"]-b["center"]
    t = d@a["axis"]
    return (abs(t)<(a["length"]+b["length"])/2+.015 and
            np.linalg.norm(d-t*a["axis"])<a["radius"]+b["radius"])


def check_run(o,points,tree):
    """Check all six longitudinal intervals against points omitted from the tile fit."""
    from site_tiles import corner_fit
    u,r,h = o["axis"],o["radius"],o["length"]/2
    local = points[tree.query_ball_point(o["center"],np.hypot(h,r+.025))]-o["center"]
    z = local@u
    radial = local-z[:,None]*u
    delta = abs(np.linalg.norm(radial,axis=1)-r)
    keep = (abs(z)<h)&(delta<min(.012,.14*r))
    if keep.sum()<36 or np.median(delta[keep])>min(.005,.08*r):
        return False
    x = np.cross(u,[0,0,1] if abs(u[2])<.9 else [1,0,0])
    angle = np.arctan2(radial[keep]@x,radial[keep]@np.cross(u,x))
    hist = np.histogram2d(z[keep],angle,bins=(6,18),range=((-h,h),(-np.pi,np.pi)))[0]
    sectors = (hist>0).sum(1)
    if sectors.min()<2 or (sectors>=4).sum()<4 or corner_fit(o,points,tree):
        return False
    o["tileCheck"] = dict(points=int(keep.sum()),sectors=sectors.tolist(),
                          median=float(np.median(delta[keep])))
    return True


def steel_conflict(pipe,steel):
    """Discard spurious circles along an I-section web or flange."""
    for member in steel:
        if abs(pipe["axis"]@member["axis"])<.999:
            continue
        x,y,z = abs((pipe["center"]-member["center"])@member["basis"])
        w,h,l = member["size"]/2
        if z>l+pipe["length"]/2-.08:
            continue
        if min(np.hypot(x,max(0,y-h)),np.hypot(max(0,x-w),abs(y-h)))<pipe["radius"]+.005:
            return True
    return False


def add_runs(objects,points,basis,*,progress=None):
    from site_tiles import windows,merge,label,corner_fit
    from geometry import frame,pipes
    from bends import connect
    reserve = np.arange(len(points))%5==4
    train,test = points[~reserve],points[reserve]
    candidates = []
    rng = np.random.default_rng(718)
    tiles = 0
    # Limit work in sparse or highly fragmented surveys. Keep overlapping margins.
    blocks = sorted(windows(train,basis,5.,.65),key=lambda w:-len(w[1]))
    blocks = [block for block in blocks[:48] if len(block[1])>=1500]
    for tiles,(key,core,ids) in enumerate(blocks,1):
        if progress:
            progress(tiles,len(blocks))
        if len(ids)>220000:
            ids = rng.choice(ids,220000,replace=False)
        xyz,normals,rotation = frame(train[ids])
        for axis in range(3):
            for dense in (False,True):
                for o in pipes(xyz,normals,axis,rotation,rng,budget=24000,dense=dense):
                    o.pop("section")
                    o.pop("basis")
                    candidates.append(dict(o,method="tile-run",blocks=[label(key)]))
    runs,_ = merge(candidates)
    known = [o for o in objects if o["type"] in ("pipe","shell")]
    steel = [o for o in objects if o.get("profile")=="I"]
    tree = cKDTree(test)
    full_tree = cKDTree(points) if runs else None
    start = len(objects)
    next_id = max((o["id"] for o in objects),default=0)+1
    for o in runs:
        if steel_conflict(o,steel) or any(crosses(o,other) for other in known) or not check_run(o,test,tree):
            continue
        if corner_fit(o,points,full_tree,boundary=True):
            continue
        o["id"] = next_id
        next_id += 1
        known.append(o)
        objects.append(o)
    del tree,full_tree,blocks,train,test
    added = objects[start:]
    if added:
        connect(objects,points,new_ids={o["id"] for o in added})
    return dict(blocks=tiles,runs=len(added),length=round(sum(o["length"] for o in added),3),
                connectors=len(objects)-start-len(added))


def obstructed(center,basis,size,objects):
    # Intersect each pipe centreline with the section box expanded by its radius.
    for o in objects:
        if o["type"]!="pipe":
            continue
        half = size/2+o["radius"]
        mid = (o["center"]-center)@basis
        delta = (o["axis"]@basis)*o["length"]/2
        fixed = abs(delta)<1.e-8
        if np.any(fixed & (abs(mid)>half)):
            continue
        bounds = (np.array([-half,half])[:,~fixed]-mid[~fixed])/delta[~fixed]
        if max(-1.,bounds.min(0).max())<=min(1.,bounds.max(0).min()):
            return True
    return False


def frame_draft(objects,gaps,points):
    """Infer only bounded gaps on repeated axes. Never change measured products."""
    from steel_gaps import counts
    index = {o["id"]:o for o in objects}
    draft = []
    first = max(index,default=0)+1
    def add(kind,center,basis,size,ids,reason):
        if obstructed(center,basis,size,objects):
            return
        draft.append(dict(id=first+len(draft),type=kind,method="frame-inference",profile="I",
                          center=center,basis=basis,axis=basis[:,2],size=size,length=size[2],
                          templateIds=ids,reason=reason,inferred=True))
    for g in gaps:
        if g["kind"]!="column" or g["pieces"] or g["offset"]>.020:
            continue
        a,b = (index[k] for k in g["ids"])
        group = a.get("columnGroup")
        if not group or group!=b.get("columnGroup"):
            continue
        width,depth,length = g["size"]
        if (length>min(2.,5*max(width,depth),1.25*min(a["length"],b["length"])) or
            min(a["length"],b["length"])<.8 or abs(a["axis"]@b["axis"])<.99995 or
            np.max(abs(a["size"][:2]-b["size"][:2]))>.025):
            continue
        repeated = any(o.get("columnGroup")==group and o["id"] not in g["ids"]
                       and np.linalg.norm(((o["center"]-g["center"])@g["basis"])[:2])<.025
                       for o in objects)
        if not repeated:
            continue
        # Require returns in the interior, not just points belonging to either end.
        extent = abs(g["basis"])@(g["size"]/2+.02)
        local = points[(abs(points-g["center"])<=extent).all(1)]
        interior = abs((local-g["center"])@g["basis"][:,2])<length*.40
        hits = counts(g,local[interior])
        if hits.sum()<12 or np.count_nonzero(hits.sum(0))<2:
            continue
        add("column",g["center"],g["basis"],g["size"],g["ids"],"aligned-columns")
    # Stop beam extensions at the nearest column face, even when two beam ends
    # are aligned through a column. Never run a beam through the column core.
    columns = [o for o in objects+draft if o["type"]=="column"]
    beams = [o for o in objects if o["type"]=="beam"]
    for beam in beams:
        basis = beam["basis"]
        for sign in (-1,1):
            axis = sign*beam["axis"]
            tip = beam["center"]+axis*beam["length"]/2
            choices = []
            for col in columns:
                x,y,z = (col["center"]-tip)@basis
                if abs(col["axis"]@basis[:,1])<.9999 or abs(x)>.04 or abs(y)>col["length"]/2:
                    continue
                gap = sign*z-abs(axis@col["basis"])@(col["size"]/2)
                if .025<gap<min(.65,.2*beam["length"]):
                    choices.append((gap,col["id"]))
            if not choices:
                continue
            gap,key = min(choices)
            mid = tip+axis*gap/2
            if any(other is not beam and abs(delta[0])<beam["size"][0] and
                   abs(delta[1])<beam["size"][1] and abs(delta[2])<(other["length"]+gap)/2
                   for other in beams for delta in [(other["center"]-mid)@basis]
                   if abs(axis@other["axis"])>.999):
                continue
            add("beam",mid,basis,np.r_[beam["size"][:2],gap],[beam["id"],key],"column-face")
    return draft
