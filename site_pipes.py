"""Audit free pipe ends using cropped observations from nearby registered scans."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial import cKDTree

from pipe_links import probe
from registration import spatial_sample
from steel_gaps import context_points

ROOT = Path(__file__).resolve().parent


def plan(stations,origin,gaps,index):
    requests = defaultdict(list)
    for i,g in enumerate(gaps):
        mid = np.add(origin,g["center"])
        ranked = sorted((float(np.linalg.norm(mid-s.origin)),s.name)
                        for s in stations.values() if s.count>0)
        names = {name for d,name in ranked[:5] if d<=14.}
        for key in g["pipeIds"]:
            names.update(index[key].get("stationsSeen",[]))
        for name in sorted(names):
            if name in stations:
                requests[name].append(i)
    return dict(requests)


def box(g):
    axis = np.asarray(g["axis"])
    u = np.cross(axis,np.eye(3)[np.argmin(abs(axis))])
    u /= np.linalg.norm(u)
    diameter = 2*(g["radius"]+.10)
    return dict(center=np.asarray(g["center"]),basis=np.column_stack([u,np.cross(axis,u),axis]),
                size=np.array([diameter,diameter,g["length"]+.30]))


def read_station(station,origin,boxes):
    stat = station.archive.stat()
    key = sha256(repr((station,stat.st_size,stat.st_mtime_ns,"v1")).encode())
    key.update(np.asarray(origin,dtype="<f8").tobytes())
    for item in boxes:
        for field in ("center","basis","size"):
            key.update(np.asarray(item[field],dtype="<f8").tobytes())
    path = ROOT/".cache"/"pipe-check"/(station.name+"-"+key.hexdigest()[:20]+".npy")
    if path.exists():
        return np.load(path,allow_pickle=False)
    points = context_points(station,origin,boxes)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        np.save(f,points,allow_pickle=False)
    Path(f.name).replace(path)
    return points


def samples(stations,origin,gaps,index,*,expanded=False):
    requests = plan(stations,origin,gaps,index)
    boxes = list(map(box,gaps))
    if expanded:
        for b in boxes:
            b["size"] = np.maximum(b["size"],[3.6,3.6,1.3])
    result = [{} for _ in gaps]
    def read(name):
        return read_station(stations[name],origin,[boxes[i] for i in requests[name]])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name,p in zip(requests,pool.map(read,requests)):
            for i in requests[name]:
                b = boxes[i]
                keep = (abs((p-b["center"])@b["basis"])<b["size"]/2+[.03,.03,0]).all(1)
                result[i][name] = p[keep]
    return result


def pooled(scans):
    clouds = [p for p in scans.values() if len(p)]
    return spatial_sample(np.vstack(clouds),.008,200000) if clouds else np.empty((0,3))

def file_samples(path,units,origin,gaps):
    """Second pass over one registered file. Keep only the neighbourhood of each gap."""
    from dense_planes import files_xyz
    boxes = list(map(box,gaps))
    if not boxes:
        return []
    clouds = [np.empty((0,3)) for _ in boxes]
    centers = np.array([b["center"] for b in boxes])
    radii = [np.linalg.norm(b["size"]/2+[.03,.03,0]) for b in boxes]
    for block in files_xyz(path,units):
        local = block-origin
        tree = cKDTree(local)
        for i,b in enumerate(boxes):
            ids = tree.query_ball_point(centers[i],radii[i])
            if not ids:
                continue
            p = local[ids]
            inside = (abs((p-b["center"])@b["basis"])<b["size"]/2+[.03,.03,0]).all(1)
            if inside.any():
                clouds[i] = np.vstack((clouds[i],p[inside]))
                if len(clouds[i])>200000:
                    clouds[i] = spatial_sample(clouds[i],.008,200000)
    return [{"input":spatial_sample(p,.008,200000) if len(p) else p} for p in clouds]


def obstruction(g,p):
    """A cap inside or a wider surface beside the proposed reach vetoes a plain tube."""
    d = p-g["center"]
    z = d@g["axis"]
    r = np.linalg.norm(d-z[:,None]*g["axis"],axis=1)
    half = g["length"]/2
    other = (abs(z)<half-.002) & (abs(r-g["radius"])>.020) & (r<g["radius"]+.10)
    bins = max(3,int(np.ceil(g["length"]/.04)))
    return int(np.histogram(z[other],bins=bins,range=(-half,half))[0].max())


REASONS = dict(linked="Добавлен прямой участок",ambiguous="Несколько вариантов стыка",
               obstacle="Точки вне поверхности трубы",missing="Недостаточно точек вдоль оси",
               sectors="Недостаточный угловой охват",residual="Большое отклонение от цилиндра",
               mixed="Нет подтверждения на отдельной станции")


def assess(g,scans,index):
    a,b = [index[k] for k in g["pipeIds"]]
    clouds = pooled(scans)
    hit = probe(a,b,clouds,cKDTree(clouds))
    if hit is None or hit["ends"]!=g["ends"]:
        raise ValueError("Геометрия стыка изменилась после подбора пар")
    peak = obstruction(hit,clouds)
    trials = []
    for name,p in scans.items():
        one = probe(a,b,p,cKDTree(p))
        extra = obstruction(hit,p)
        peak = max(peak,extra)
        trials.append(dict(name=name,support=one["support"],sectors=one["sectors"],
                           maxSpacing=one["maxSpacing"],residual=one["residual"],
                           obstaclePeak=extra,passed=bool(one["eligible"] and extra<12)))
    witnesses = [r["name"] for r in trials if r["passed"]]
    if g["ambiguous"]:
        reason = "ambiguous"
    elif peak>=12 or hit["widePeak"]>=12:
        reason = "obstacle"
    elif hit["maxSpacing"]>min(.055,hit["length"]/4):
        reason = "missing"
    elif min(hit["sectors"])<5:
        reason = "sectors"
    elif hit["residual"] is None or hit["residual"]>.005:
        reason = "residual"
    elif not hit["eligible"]:
        reason = "missing"
    elif not witnesses:
        reason = "mixed"
    else:
        reason = "linked"
    delta = clouds-hit["center"]
    z = delta@hit["axis"]
    radial = np.linalg.norm(delta-z[:,None]*hit["axis"],axis=1)
    inside = (abs(z)<hit["length"]/2+.12)&(radial<hit["radius"]+.1)
    preview = delta[inside]
    if len(preview)>1800:
        preview = np.random.default_rng(42).choice(preview,1800,replace=False)
    check = dict(reason=reason,message=REASONS[reason],witnesses=witnesses,trials=trials,
                 overviewSupport=g["support"],support=hit["support"],residual=hit["residual"],
                 maxSpacing=hit["maxSpacing"],sectors=hit["sectors"],obstaclePeak=peak,
                 pointsMM=np.rint(preview*1000).astype(int).tolist())
    hit.pop("eligible")
    if reason=="obstacle":
        from joint_context import check_band
        check["band"] = check_band(g,scans,clouds)
    return hit,check


def densify(parts,origin,meta,cloud=None,units="m"):
    from collections import Counter
    index = {o["id"]:o for o in parts}
    gaps = [g for o in parts for g in o.get("gapReviews",[])]
    if not gaps:
        return
    if cloud is None:
        from recap import catalog
        stations = catalog(ROOT)[0]
        observations = samples(stations,origin,gaps,index)
    else:
        observations = file_samples(cloud,units,origin,gaps)
    decisions = Counter()
    used = {(pid,end) for o in parts if "pipeIds" in o for pid,end in zip(o["pipeIds"],o["ends"])}
    length = 0.
    next_id = max(index)+1
    for g,scans in zip(gaps,observations,strict=True):
        hit,check = assess(g,scans,index)
        reason = check["reason"]
        decisions[reason] += 1
        if reason!="linked":
            g["pipeCheck"] = check
            continue
        ports = set(zip(hit["pipeIds"],hit["ends"]))
        if used.intersection(ports):
            raise ValueError("Конец трубы уже занят")
        used.update(ports)
        names = [r["name"] for r in check["trials"] if r["support"]] if cloud is None else []
        parts.append(dict(hit,id=next_id,blocks=[],stationsSeen=names,pipeCheck=check))
        next_id += 1
        length += hit["length"]
    for o in parts:
        if "gapReviews" in o:
            remaining = [g for g in o.pop("gapReviews") if "pipeCheck" in g]
            if remaining:
                o["gapReviews"] = remaining
    meta["pipeAudit"] = dict(checked=len(gaps),added=decisions["linked"],length=length,
                             sources=len({n for sc in observations for n in sc}),
                             decisions=dict(decisions))


def write_report(path,objects):
    import csv
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        out = csv.writer(stream,delimiter=";")
        out.writerow(["Труба 1","Труба 2","ID вставки IFC","Длина, мм","Решение","Точек в обзоре",
                      "Точек в допуске","Макс. пробел, мм","Медиана, мм","Секторы из 16",
                      "Пик посторонних точек","Подтвердили","Проверены","Поверхности IFC","Наружный пояс"])
        for o in objects:
            for g in [o,*o.get("gapReviews",[])]:
                if "pipeCheck" not in g:
                    continue
                c = g["pipeCheck"]
                out.writerow([*g["pipeIds"],g.get("id",""),round(g["length"]*1000,1),c["message"],
                              c["overviewSupport"],c["support"],round(c["maxSpacing"]*1000,1),
                              round(c["residual"]*1000,2) if c["residual"] is not None else "",
                              " / ".join(map(str,c["sectors"])),c["obstaclePeak"],
                              ", ".join(c["witnesses"]),", ".join(t["name"] for t in c["trials"]),
                              ", ".join(map(str,c.get("surfaceIds",[]))),
                              ("кандидат" if c.get("band") else "не подтверждён") if "band" in c else ""])
