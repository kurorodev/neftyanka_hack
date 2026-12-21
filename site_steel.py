"""Fine I-section search and held-out surface checks in each registered RCP scan."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial import cKDTree

from assembly import ROOT, narrow_faces
from geometry import frame
from profiles import profiles, paired_profiles, overlaps_profile
from recap import read_cloud

LIMIT = 650_000
RADIUS = 15.


def check_section(o, points):
    """Count support on the web and each flange in eight axial intervals."""
    width,depth,length = o["size"]
    x,y,z = ((points-o["center"])@o["basis"]).T
    inside = abs(z)<=length/2
    web = inside & (abs(y)<depth/2-.02)
    wing = inside & (abs(x)>.025) & (abs(x)<=width/2)
    bins = np.clip(((z/length+.5)*8).astype(int),0,7)
    counts,errors = [],[]
    for mask,dist in [(web,abs(x)),(wing,abs(y+depth/2)),(wing,abs(y-depth/2))]:
        near = mask & (dist<=.012)
        counts.append(np.bincount(bins[near],minlength=8))
        errors.append(dist[near])
    errors = np.concatenate(errors)
    occupied = np.array(counts)>=3
    return dict(points=len(errors),slices=occupied.sum(1).tolist(),
                common=int(occupied.all(0).sum()),
                median=float(np.median(errors)) if len(errors) else None)


def fit(points):
    from columns import trace_columns
    from repeated_steel import SteelSample
    from steel_ends import refine_steel
    xyz,normals,basis = frame(points)
    seeds = []
    faces = list(narrow_faces(xyz,normals,basis,seeds))
    parts = []
    for axis in range(3):
        eligible = [f for f in faces if f["size"].argmax()==axis]
        if not eligible:
            continue
        tree = cKDTree(np.delete(xyz,axis,1))
        fits = [o for _,o in profiles(eligible,basis,xyz,tree,axis)]
        fits.extend(o for _,_,o in paired_profiles(eligible,basis,xyz,tree,axis))
        for o in sorted(fits,key=lambda o:-o["length"]):
            if not overlaps_profile(o,parts):
                parts.append(dict(o,id=len(parts)+1))
        del tree
    trace_columns(parts,points)
    refine_steel(parts,points)
    if len(seeds)>=2:
        sample = SteelSample()
        sample.add(xyz)
        sample.complete(parts,seeds,basis)
    return parts


def measure(station):
    points,_ = read_cloud(station,limit=LIMIT)
    points = points[np.linalg.norm(points,axis=1)<RADIUS]
    reserve = np.arange(len(points))%3==2
    train,test = points[~reserve],points[reserve]
    parts = fit(train) if len(train)>=100 else []
    if parts:
        tree = cKDTree(test)
        for o in parts:
            ids = tree.query_ball_point(o["center"],np.linalg.norm(o["size"])/2+.025)
            o["heldOut"] = check_section(o,test[ids])
        save_reserve(station,test,parts)
    return dict(station=station.name,fitPoints=len(train),testPoints=len(test),members=parts)


def cache_file(station):
    stat = station.archive.stat()
    key = sha256(repr((station,stat.st_size,stat.st_mtime_ns,LIMIT,RADIUS,"v1")).encode()).hexdigest()[:16]
    return ROOT/".cache"/"site-steel"/f"{station.name}-{key}.json"


def extract(station):
    path = cache_file(station)
    if path.exists():
        row = json.loads(path.read_text(encoding="utf-8"))
        if reserve_path(station).exists() or not any(supported(o["heldOut"]) for o in row["members"]):
            return row
    result = measure(station)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False,mode="w",encoding="utf-8") as f:
        json.dump(result,f,default=lambda v:v.tolist(),allow_nan=False)
    Path(f.name).replace(path)
    return json.loads(path.read_text(encoding="utf-8"))


def observations(stations,progress=print):
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,row in enumerate(pool.map(extract,stations.values()),1):
            if i%20==0 or i==len(stations):
                progress(f"Плотный поиск каркаса · {i}/{len(stations)}")
            yield row

def supported(check):
    return (check["common"]>=4 and min(check["slices"])>=5
            and check["median"] is not None and check["median"]<=.006)


def reserve_path(station):
    return cache_file(station).with_suffix(".npy")


def save_reserve(station,test,parts):
    """Keep each validation point once, including context around the fitted section."""
    keep = np.zeros(len(test),dtype=bool)
    for o in parts:
        if not supported(o["heldOut"]):
            continue
        local = (test-o["center"])@o["basis"]
        keep |= (abs(local)<=np.asarray(o["size"])/2+.05).all(1)
    if keep.any():
        path = reserve_path(station)
        path.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=path.parent,delete=False) as f:
            np.save(f,test[keep],allow_pickle=False)
        Path(f.name).replace(path)


def confirmed_members(members):
    good = [o for o in members if supported(o["heldOut"])]
    ids = {o["id"] for o in good}
    return [o for o in good if o["method"]!="repeated-flange"
            or any(i!=o["id"] and i in ids for i in o["peerIds"])]


def dense_members(stations,origin,meta,progress=print):
    results = []
    summary = dict(fitPoints=0,testPoints=0,proposed=0,accepted=0,stations=0,missingPeer=0)
    for row in observations(stations,progress):
        name = row["station"]
        station = stations[name]
        for k in ("fitPoints","testPoints"):
            summary[k] += row[k]
        summary["proposed"] += len(row["members"])
        selected = confirmed_members(row["members"])
        summary["missingPeer"] += sum(supported(o["heldOut"]) for o in row["members"])-len(selected)
        if not selected:
            continue
        summary["stations"] += 1
        shift = np.subtract(station.origin,origin)
        reserve = np.load(reserve_path(station),allow_pickle=False)+shift
        for o in selected:
            for k in ("id","columnGroup","templateIds","peerIds","beamContacts","heldOut"):
                o.pop(k,None)
            for k in ("center","axis","size","basis"):
                o[k] = np.asarray(o[k])
            o["center"] += shift
            if "endCheck" in o:
                before = o["endCheck"]["original"]
                before["center"] = before["center"]+shift
            o.update(station=name,blocks=[],_reserve={name:reserve})
            results.append(o)
    summary["accepted"] = len(results)
    meta["denseSteel"] = summary
    return results


def validate_merged(parts,meta):
    """Recheck the final extents. A merged profile can differ from either measurement."""
    from repeated_steel import compatible
    steel = [o for o in parts if o.get("profile")=="I"]
    total = 0
    passed = 0
    for o in parts:
        reserve = o.pop("_reserve",None)
        if not reserve:
            continue
        total += 1
        p = np.concatenate(list(reserve.values()))
        check = check_section(o,p)
        check.update(stations=sorted(reserve),passed=supported(check))
        passed += int(check["passed"])
        local = (p-o["center"])@o["basis"]
        near = local[(abs(local)<=o["size"]/2+[.03,.03,0]).all(1),:2]
        step = max(1,(len(near)+599)//600)
        check["plotMM"] = np.rint(near[::step]*1000).astype(int).tolist()
        o["steelCheck"] = check
        if o["method"]=="repeated-flange":
            o["peerIds"] = [p["id"] for p in steel if p is not o and
                            compatible(o,p) and compatible(p,o)]
    if "denseSteel" in meta:
        meta["denseSteel"].update(final=total,passed=passed)

def contains_narrower(a,b):
    """Same web, same depth and full axial containment. Check the extra flange width."""
    if ("_reserve" not in a or "_reserve" in b or a["size"][0]<=b["size"][0]+.018
            or abs(a["size"][1]-b["size"][1])>.008):
        return False
    x,y,z = (b["center"]-a["center"])@a["basis"]
    if np.hypot(x,y)>.008 or abs(z)+b["length"]/2>a["length"]/2:
        return False
    p = np.concatenate(list(a["_reserve"].values()))
    u,v,t = ((p-a["center"])@a["basis"]).T
    inside = (abs(t-z)<=b["length"]/2)&(abs(u)<=a["size"][0]/2)
    extra = b["size"][0]/2+.01
    for side in (-1,1):
        wing = inside & (abs(v-side*a["size"][1]/2)<.012)
        if min(np.sum(wing & (u>extra)),np.sum(wing & (u<-extra)))>=12:
            return True
    return False


def flange_conflict(pipe,member):
    """Check suspected tangent circles against validation points from the same reach."""
    if abs(pipe["axis"]@member["axis"])<.9995:
        return False
    u,v,z = (pipe["center"]-member["center"])@member["basis"]
    w,h,l = member["size"]/2
    r = pipe["radius"]
    if abs(abs(u)-r)>.015 or abs(abs(v)+r-h)>.015 or abs(u)>w+.01:
        return False
    # Require the complete ring to fit in the cached validation volume.
    if abs(u)+r>w+.035 or abs(z)+pipe["length"]/2>l+.03:
        return False
    xyz = np.concatenate(list(member["_reserve"].values()))
    x,y,t = ((xyz-member["center"])@member["basis"]).T
    near = ((abs(t-z)<pipe["length"]/2) &
            (abs(np.hypot(x-u,y-v)-r)<min(.012,.15*r)))
    faces = ((abs(x)<.012)&(abs(y)<=h+.012)) | ((abs(abs(y)-h)<.012)&(abs(x)<=w+.012))
    return (near.sum()>=30 and np.mean(faces[near])>=.95
            and np.ptp(t[near])>.6*pipe["length"])
