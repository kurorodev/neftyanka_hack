"""Audit gaps between adjacent I-sections. Coordinates are local metres."""
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree

from columns import measure, runs
from repeated_steel import compatible


def intervals(objects):
    steel = [o for o in objects if o.get("profile")=="I" and o["method"]!="steel-gap"]
    for a,b in combinations(steel,2):
        if not (compatible(a,b) and compatible(b,a)):
            continue
        if (b["center"]-a["center"]) @ a["axis"] < 0:
            a,b = b,a
        basis = a["basis"]
        delta = (b["center"]-a["center"]) @ basis
        length = delta[2]-(a["length"]+b["length"])/2
        if length < .10:
            continue
        mid = (a["center"]+b["center"])/2+a["axis"]*(a["length"]-b["length"])/4
        # Do not jump over a shorter or differently sized member on this line.
        blocked = False
        for other in steel:
            if other is a or other is b or abs(a["axis"] @ other["axis"])<.999:
                continue
            d = (other["center"]-mid) @ basis
            if np.linalg.norm(d[:2])<.08 and abs(d[2])<(other["length"]+length)/2:
                blocked = True
                break
        if blocked:
            continue
        size = np.r_[np.mean([a["size"][:2],b["size"][:2]],axis=0),length]
        yield dict(ids=[a["id"],b["id"]],kind=a["type"],center=mid,basis=basis,
                   size=size,offset=float(np.linalg.norm(delta[:2])),
                   group=a.get("columnGroup"),count=max(1,int(np.floor(length/.115))))


def context_points(station, origin, gaps):
    """Clip an additional RCP station to gap bounds before merging observations."""
    from recap import station_blocks
    from registration import station_rotation, spatial_sample
    rotation = station_rotation(station)
    offset = np.subtract(station.origin,origin)
    boxes = [(g["center"],g["basis"],g["size"]/2+[.03,.03,0]) for g in gaps]
    parts = []
    if not boxes:
        return np.empty((0,3))
    regions = []
    for center,basis,half in boxes:
        mid = (center-offset) @ rotation
        radius = abs(rotation.T @ basis) @ half
        regions.append((mid-radius,mid+radius))
    for block in station_blocks(station,regions=regions):
        p = block @ rotation.T+offset
        keep = np.zeros(len(p),bool)
        for center,basis,half in boxes:
            ids = np.flatnonzero(abs(p[:,2]-center[2])<abs(basis[2]) @ half)
            keep[ids] |= (abs((p[ids]-center) @ basis)<half).all(1)
        if keep.any():
            parts.append(p[keep])
    return spatial_sample(np.vstack(parts),.008,200000) if parts else np.empty((0,3))


def counts(gap, xyz):
    """Record face hits within 14 mm. These alone cannot authorize infill."""
    width,depth,length = gap["size"]
    x,y,z = ((xyz-gap["center"]) @ gap["basis"]).T
    wing = (abs(x)>.03) & (abs(x)<=width/2)
    near = [(abs(y)<depth/2-.02)&(abs(x)<.014)]
    near.extend(wing & (abs(y-sign*depth/2)<.014) for sign in (-1,1))
    return np.array([np.histogram(z[m],gap["count"],range=(-length/2,length/2))[0] for m in near])


def supported(gap, xyz):
    width,depth,length = gap["size"]
    if gap["count"]<3 or gap["offset"]>.025:
        return
    q = (xyz-gap["center"]) @ gap["basis"]
    q = q[(abs(q)<gap["size"]/2+[.02,.02,0]).all(1)]
    edges = np.linspace(-length/2,length/2,gap["count"]+1)
    q = q[np.argsort(q[:,2])]
    strips = np.split(q,np.searchsorted(q[:,2],edges[1:-1]))
    local = [measure(strip,width,depth) for strip in strips]
    for run in runs([i for i,v in enumerate(local) if v is not None]):
        planes = np.median([local[i][0] for i in run],axis=0)
        if np.max(abs(planes-[0,-depth/2,depth/2]))>.014:
            continue
        web,low,high = planes
        accepted = []
        for i in run:
            strip = strips[i]
            if measure(strip,width,depth,planes) is None:
                continue
            x,y,z = strip.T
            wing = (abs(x-web)>.03)&(abs(x-web)<=width/2)
            masks = [(abs(x-web)<.014)&(y>low+.02)&(y<high-.02)]
            masks.extend(wing & (abs(y-level)<.014) for level in (low,high))
            # Each face must reach both edges of the slice, with no blind
            # region longer than 45 mm. No interpolation across an empty slice.
            if all(np.diff(np.r_[edges[i],z[m],edges[i+1]]).max()<=.045 for m in masks):
                accepted.append(i)
        for part in runs(accepted):
            v = np.vstack([strips[i] for i in part])
            x,y,z = v.T
            wing = (abs(x-web)>.03)&(abs(x-web)<=width/2)
            faces = [(abs(x-web)<.014)&(y>low+.02)&(y<high-.02)]
            faces.extend(wing&(abs(y-level)<.014) for level in (low,high))
            start = max(z[m].min() for m in faces)
            end = min(z[m].max() for m in faces)
            if end-start<.30 or not any(np.min(x[m]-web)<-.18*width and
                                        np.max(x[m]-web)>.18*width for m in faces[1:]):
                continue
            err = measure(v[(z>=start)&(z<=end)],width,depth,planes)
            if err is None:
                continue
            yield dict(type=gap["kind"],profile="I",method="steel-gap",
                       templateIds=gap["ids"],basis=gap["basis"],axis=gap["basis"][:,2],
                       center=gap["center"]+gap["basis"] @ [web,(low+high)/2,(start+end)/2],
                       size=np.array([width,high-low,end-start]),length=end-start,
                       strips=len(part),support=len(err[1]),residual=np.median(err[1]),
                       webThickness=None,flangeThickness=None)


def inspect(objects, points, gaps, extra=None, station=None, picks=None):
    if not gaps:
        return
    tree = cKDTree(points)
    next_id = max(o["id"] for o in objects)+1
    for index,gap in enumerate(gaps):
        if picks is not None:
            station,extra = picks.get(index,(None,None))
        if station:
            gap["contextStation"] = station
        radius = np.linalg.norm(gap["size"]/2+.04)
        local = points[tree.query_ball_point(gap["center"],radius)]
        gap["hits"] = counts(gap,local).tolist()
        gap["pieces"] = []
        if extra is not None:
            gap["contextHits"] = counts(gap,extra).tolist()
            local = np.vstack([local,extra])
        for obj in supported(gap,local):
            obj["id"] = next_id
            next_id += 1
            if gap["group"]:
                obj["columnGroup"] = gap["group"]
            if station:
                obj["contextStation"] = station
            objects.append(obj)
            gap["pieces"].append(obj["id"])
