"""Overlapping XY blocks of a registered survey. All distances in metres."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from scan_to_bim import ROOT, reconstruct_local

MAX_POINTS = 4000000
CORE_LIMIT = 300000
TYPES = ("pipe","column","beam","shell")


def address(points, basis, width):
    return np.floor((points @ basis)[:,:2]/width).astype(np.int64)


def label(key):
    return f"{key[0]:+d}/{key[1]:+d}"


def groups(keys):
    order = np.lexsort((keys[:,1],keys[:,0]))
    cuts = np.flatnonzero((np.diff(keys[order],axis=0)!=0).any(1))+1
    return {tuple(keys[idx[0]]):idx for idx in np.split(order,cuts) if len(idx)}


def survey():
    from recap import catalog
    from assembly import prepare, cache_path, station_parts
    from generator import load_model, WEIGHTS
    from overview import build
    from scipy.spatial.transform import Rotation
    from plant_project import ROOT as survey_root
    stations = catalog(survey_root)[0]
    if not stations:
        raise ValueError("Нет станций RCP")
    points = build(stations)
    origin = np.round(np.median(points,axis=0))
    prepare(stations)
    headings = []
    for st in stations.values():
        with np.load(cache_path(st)) as data:
            rot = data["rotation"]
            if int(data["sampled"])>=1000:
                headings.append(np.arctan2(rot[1,0],rot[0,0]))
    # Yaw is defined modulo a quarter turn. Only the block grid needs a
    # common direction. Local detection still estimates its own orientation.
    yaw = (np.angle(np.mean(np.exp(4j*np.array(headings))))/4)%(np.pi/2) if headings else 0
    basis = Rotation.from_euler("z",yaw).as_matrix()
    model = load_model() if WEIGHTS.is_file() else None
    pipes = [o for o in station_parts(stations.values(),origin,model) if o["type"]=="pipe"]
    from site_steel import dense_members
    meta = dict(source="RCP",stations=list(stations),
                records=sum(s.count for s in stations.values()),stationCandidates=len(pipes))
    steel = dense_members(stations,origin,meta)
    return points-origin,origin,basis,pipes+steel,meta


def file_points(path, units, width, *, max_points=MAX_POINTS, core_limit=CORE_LIMIT):
    """Spool by core, then limit dense cells before loading the working sample."""
    from dense_planes import files_xyz
    basis = np.eye(3)
    origin = None
    with tempfile.TemporaryDirectory(prefix="scanbim-blocks-") as directory:
        folder = Path(directory)
        sizes = Counter()
        for block in files_xyz(path,units):
            if not len(block):
                continue
            if origin is None:
                origin = np.round(np.median(block,axis=0))
            local = block-origin
            if np.max(abs(local))>10000:
                raise ValueError("Проверьте единицы. Участок выходит за пределы 10 км от начала")
            for key,idx in groups(address(local,basis,width)).items():
                sizes[key] += len(idx)
                if len(sizes)>10000:
                    raise ValueError("Слишком много блоков. Проверьте единицы координат")
                with (folder/f"{key[0]}_{key[1]}").open("ab") as dst:
                    local[idx].tofile(dst)
        if sum(sizes.values())<100:
            raise ValueError("Нужно не менее 100 точек")
        limit = core_limit
        if sum(min(limit,n) for n in sizes.values())>max_points:
            lo,hi = 1,limit
            while lo<hi:
                mid=(lo+hi+1)//2
                if sum(min(mid,n) for n in sizes.values())<=max_points:
                    lo=mid
                else:
                    hi=mid-1
            limit=lo
        points = np.empty((sum(min(limit,n) for n in sizes.values()),3))
        offset = 0
        for key,n in sorted(sizes.items()):
            arr = np.memmap(folder/f"{key[0]}_{key[1]}",mode="r",dtype=np.float64,shape=(n,3))
            ids = np.arange(min(limit,n),dtype=np.int64)*n//min(limit,n)
            points[offset:offset+len(ids)] = arr[ids]
            offset += len(ids)
            del arr
    return points,origin,basis,[],dict(source=path.name,stations=[],records=sum(sizes.values()),
                                      stationCandidates=0,limitPerCore=limit)


def windows(points,basis,width,margin):
    xy = (points @ basis)[:,:2]
    cells = groups(np.floor(xy/width).astype(np.int64))
    for key,core in cells.items():
        low = np.array(key)*width
        nearby = [core]
        for x in range(key[0]-1,key[0]+2):
            for y in range(key[1]-1,key[1]+2):
                if (x,y)==key or (x,y) not in cells:
                    continue
                ids = cells[x,y]
                inside = ((xy[ids]>=low-margin)&(xy[ids]<low+width+margin)).all(1)
                nearby.append(ids[inside])
        yield key,core,np.concatenate(nearby)


def detect(points,origin,basis,seeds,meta,width,margin,progress=print):
    from repeated_steel import SteelSample
    tiles,found = [],[]
    for key,core,ids in windows(points,basis,width,margin):
        code = label(key)
        info = dict(key=list(map(int,key)),code=code,points=len(core),window=len(ids),
                    center=points[core].mean(0),low=points[core].min(0),high=points[core].max(0))
        tiles.append(info)
        nearby = points[ids]
        parts = []
        if len(nearby)>=100:
            flange_seeds = []
            raw,_ = reconstruct_local(code,nearby,origin,vote_budget=30000,flange_seeds=flange_seeds)
            parts = [o for o in raw["objects"] if o["type"] in TYPES]
            if len(flange_seeds)>=2:
                steel = SteelSample()
                steel.add(nearby @ raw["basis"])
                steel.complete(parts,flange_seeds,raw["basis"])
        info["detections"] = len(parts)
        for o in parts:
            # IDs and relationships from a local run are not global IDs.
            for field in ("id","sourceFaceId","flangeFaceIds","templateIds","columnGroup",
                          "peerIds","beamContacts","scanCheck"):
                o.pop(field,None)
            o["blocks"] = [code]
            found.append(o)
        if len(tiles)%10==0:
            progress(f"Блоков {len(tiles)}, кандидатов {len(found)}")
    meta.update(width=width,margin=margin,tiles=tiles,sampled=len(points),tileCandidates=len(found))
    for o in seeds:
        o["blocks"] = []
    return found+seeds


def encode(obj):
    return obj.tolist()


def overlap(a,b):
    """Return union bounds on a's axis only for matching, overlapping reaches."""
    kind = a["type"]
    if kind != b["type"]:
        return
    u,v = a["axis"],b["axis"]
    dot = float(u@v)
    if abs(dot)<.9995:
        return
    tol = .018
    if kind in ("pipe","shell"):
        r = min(a["radius"],b["radius"])
        if abs(a["radius"]-b["radius"])>min(.012,.10*r):
            return
        tol = min(tol,.25*r)
    else:
        if abs(a["basis"][:,0]@b["basis"][:,0])<.999:
            return
        if max(abs(a["size"][:2]-b["size"][:2]))>.018:
            from site_steel import contains_narrower
            if not contains_narrower(a,b):
                return
    delta = b["center"]-a["center"]
    d = float(delta@u)
    half = a["length"]/2
    other = b["length"]*abs(dot)/2
    lo,hi = d-other,d+other
    if min(half,hi)-max(-half,lo)<min(.10,.4*min(half,other)):
        return
    # Limit drift even on the extension beyond the overlap.
    offset = delta-u*d
    drift = (v-u*dot)*b["length"]/2
    if max(np.linalg.norm(offset+drift),np.linalg.norm(offset-drift))>tol:
        return
    if kind=="shell":
        # A partial scan can see a much shorter arc of the same vessel.
        # Keep the wider observed arc intact, including its evidence grid.
        if min(half,hi)-max(-half,lo)<.98*(hi-lo):
            return
        x,y = a["startDir"],b["startDir"]
        start = np.arctan2(np.cross(x,y)@u,x@y)
        if dot<0:
            start -= b["sweep"]
        # A near-complete scan has an arbitrary seam. Count both sides of it.
        shared = sum(max(0.,min(a["sweep"],t+b["sweep"])-max(0.,t))
                     for t in (start-2*np.pi,start,start+2*np.pi))
        if shared>=.90*b["sweep"]:
            return -half,half
        return
    return min(-half,lo),max(half,hi)


def merge(candidates):
    def priority(o):
        return (-o.get("sweep",0),-o["length"],-o["support"],o["residual"],o["type"],*o["center"],
                *o["axis"],o.get("radius",0),o.get("station",""),tuple(o["blocks"]))
    parts = []
    for item in candidates:
        stations = [item["station"]] if item.get("station") else []
        parts.append(dict(item,observations=1,stationsSeen=stations))
    extended = 0
    while parts:
        parts.sort(key=priority)
        tree = cKDTree([o["center"] for o in parts])
        kept = []
        removed = set()
        for i,a in enumerate(parts):
            if i in removed:
                continue
            kept.append(a)
            for j in sorted(tree.query_ball_point(a["center"],a["length"]+.02)):
                if j<=i or j in removed:
                    continue
                b = parts[j]
                bounds = overlap(a,b)
                if bounds is None:
                    continue
                removed.add(j)
                a["observations"] += b["observations"]
                if "_reserve" in b:
                    a["_reserve"] = {**a.get("_reserve",{}),**b["_reserve"]}
                for key in ("blocks","stationsSeen"):
                    a[key] = sorted(set(a[key]+b[key]))
                lo,hi = bounds
                if hi-lo>a["length"]+1e-8:
                    extended += 1
                    a["center"] = a["center"]+a["axis"]*((lo+hi)/2)
                    a["length"] = hi-lo
                    a.pop("endCheck",None)
                    if "size" in a:
                        a["size"] = np.r_[a["size"][:2],hi-lo]
        parts = kept
        if not removed:
            break
    for i,part in enumerate(parts,1):
        part["id"] = i
    return parts,dict(merged=len(candidates)-len(parts),extensions=extended,
                      multiBlock=sum(len(o["blocks"])>1 for o in parts))


def corner_fit(o,points,tree,*,boundary=False):
    """Two perpendicular tangent planes can look like arcs near a wall/floor joint."""
    u,r,h = o["axis"],o["radius"],o["length"]/2
    if abs(u[2])>.01:
        return False
    x = np.cross(u,[0.,0.,1.])
    x /= np.linalg.norm(x)
    y = np.cross(x,u)
    v = points[tree.query_ball_point(o["center"],np.hypot(h,2.1*r))]-o["center"]
    z = v@u
    v = v[abs(z)<h]
    a,b = v@x,v@y
    tol = min(.012,.12*r)
    ring = abs(np.hypot(a,b)-r)<(min(.012,.14*r) if boundary else tol)
    if boundary:
        tol = min(.016,.14*r)
    if ring.sum()<40:
        return False
    def plane(depth,across):
        for sign in (-1,1):
            on = across[abs(depth-sign*r)<tol]/r
            wings = [((k*on>.62)&(k*on<1.6)).sum() for k in (-1,1)]
            middle = (abs(on)<.6).sum()
            # At the outer edge a floor or wall can stop exactly at the joint.
            if boundary and middle>=18 and max(wings)>=max(12,.32*middle):
                yield abs(depth[ring]-sign*r)<tol
            elif not boundary and middle>=20 and min(wings)>=max(12,.15*middle):
                yield abs(depth[ring]-sign*r)<tol
    # Keep a pipe running beside two walls if its curved surface has its own support.
    first,second = list(plane(a,b)),list(plane(b,a))
    return bool(first and second and np.mean(np.logical_or.reduce(first+second))>(.86 if boundary else .90))


def assemble(candidates,points,basis,meta,*,origin=None,cloud=None,units='m'):
    from columns import column_groups
    from bends import connect
    tree = cKDTree(points)
    valid = [o for o in candidates if o["type"]!="pipe" or not corner_fit(o,points,tree)]
    del tree
    meta["cornerRejected"] = len(candidates)-len(valid)
    if "denseSteel" in meta:
        from site_steel import flange_conflict
        steel = [o for o in valid if "_reserve" in o]
        before = len(valid)
        valid = [o for o in valid if o["type"]!="pipe" or
                 not any(flange_conflict(o,m) for m in steel)]
        meta["denseSteel"]["pipeRejected"] = before-len(valid)
    # Keep IDs of existing members and derived geometry stable when adding horizontal shells.
    horizontal,extra = merge([o for o in valid if o.get("orientation")=="horizontal"])
    parts,stats = merge([o for o in valid if o.get("orientation")!="horizontal"])
    for key in stats:
        stats[key] += extra[key]
    meta.update(stats)
    if "denseSteel" in meta:
        from site_steel import validate_merged
        validate_merged(parts,meta)
    for i,group in enumerate(column_groups(parts),1):
        for o in group:
            o["columnGroup"] = f"C{i}"
    count = len(parts)
    audit = origin is not None and (bool(meta.get("stations")) or cloud is not None)
    connect(parts,points,defer_links=audit)
    if audit:
        from site_pipes import densify
        densify(parts,origin,meta,cloud,units)
    meta["connectors"] = len(parts)-count
    if audit and cloud is None:
        from joint_context import add_surfaces
        add_surfaces(parts,origin,basis,meta)
    if audit:
        from site_planes import add_levels
        add_levels(parts,points,origin,basis,meta,cloud)
        if cloud is None:
            from recap import catalog
            from site_reaches import add_reaches
            from plant_project import ROOT as survey_root
            stations = catalog(survey_root)[0]
            add_reaches(parts,stations,origin,meta)
    for o in horizontal:
        o["id"] = len(parts)+1
        parts.append(o)
    if audit:
        from equipment import inspect
        inspect(parts,points,stations if cloud is None else None,origin)
        from site_bends import recover
        report = recover(parts,origin,stations=stations if cloud is None else None,cloud=cloud,units=units)
        if report:
            meta["bendAudit"] = report
            meta["connectors"] += report["added"]
        from tees import recover as recover_tees
        report = recover_tees(parts,origin,stations=stations if cloud is None else None,cloud=cloud,units=units)
        if report:
            meta["teeAudit"] = report
            meta["connectors"] += report["added"]
        from flanges import recover as recover_rims
        report = recover_rims(parts,origin,stations=stations if cloud is None else None,cloud=cloud,units=units)
        if report:
            meta["rimAudit"] = report
    tiles = {t["code"]:t for t in meta["tiles"]}
    for tile in tiles.values():
        tile["objects"] = 0
    for o in parts:
        key = address(np.asarray(o["center"])[None,:],basis,meta["width"])[0]
        code = label(key)
        if code not in tiles:
            code = min(tiles,key=lambda c:np.linalg.norm(tiles[c]["center"]-o["center"]))
        o["ownerBlock"] = code
        tiles[code]["objects"] += 1
    return parts


def export(base,points,origin,basis,objects,meta,ifc_python,catalog=None):
    from semantics import assign, write_ply
    from generator import WEIGHTS
    from cad_matching import CAD_COLUMNS, csv_values
    from tees import CSV_COLUMNS as TEE_COLUMNS, csv_fields as tee_fields
    from flanges import CSV_COLUMNS as RIM_COLUMNS, csv_fields as rim_fields
    ids,labels,errors = assign(points,objects,basis,tree=cKDTree(points))
    if catalog is not None:
        from cad_matching import apply_catalog
        meta["catalog"] = apply_catalog(objects, points, ids, catalog)
    # Count each point only once even where two detection windows overlap.
    order = np.argsort(ids)
    bounds = np.r_[0,np.cumsum(np.bincount(ids,minlength=len(objects)+1))]
    for o in objects:
        i = o["id"]
        hits = order[bounds[i]:bounds[i+1]]
        o["sampleHits"] = len(hits)
        o["sampleMedian"] = float(np.median(errors[hits])) if len(hits) else None
    step = max(1,(len(points)+749999)//750000)
    preview = points[::step]
    meta.update(assigned=int(np.count_nonzero(ids)),preview=len(preview),
                classes=dict(Counter(o["type"] for o in objects)))
    if "completion" in meta:
        extra = meta["completion"]
        extra["pipeHits"] = sum(o["sampleHits"] for o in objects if o["method"]=="section-vote")
        extra["gridHits"] = sum(o["sampleHits"] for o in objects if o["method"]=="survey-grid")
    data = dict(name=meta["source"],origin=origin,basis=basis,units="m",objects=objects,
                sampled=len(points),status="unverified candidates",neural=WEIGHTS.is_file(),tiling=meta)
    if "frameGaps" in meta:
        data["frameGaps"] = meta["frameGaps"]
        data["tiling"] = {k:v for k,v in meta.items() if k!="frameGaps"}
    if "catalog" in meta:
        data["catalog"] = meta["catalog"]
    raw = json.dumps(data,ensure_ascii=False,default=encode,allow_nan=False)
    base.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base.parent) as tmp:
        def target(ext):
            return Path(tmp)/(base.name+"."+ext)
        model = target("ifc") if objects else None
        target("json").write_text(raw,encoding="utf-8")
        if model:
            subprocess.run([ifc_python,"-B",ROOT/"ifc_export.py",target("json"),model],check=True)
        elif Path(str(base)+".ifc").exists():
            raise ValueError("Нет объектов IFC. Выберите новое имя результата, чтобы исключить старый IFC")
        with target("csv").open("w",encoding="utf-8-sig",newline="") as stream:
            out = csv.writer(stream,delimiter=";")
            out.writerow(["ID","Класс","Блок","X, м","Y, м","Z, м","Длина, м","Радиус, м",
                          "Точек в выборке","Медиана, мм","Блоки поиска","Станции","Проверочных точек","Три грани из 8 срезов",
                          "Медиана проверки, мм","В IFC","Площадь по сетке, м²","Ячеек проверено","Ячеек занято","Соседние поверхности",
                          "Ячеек добавлено по плотным сканам","Добавлено, м²","Параллельные участки с общей границей","Шаг сетки, м","Участки каркаса по краям",
                          "Связанный элемент ёмкости","Ячеек цилиндра из 240","Ячеек с нескольких станций","Ось цилиндра","Геометрические примыкания ID"] + CAD_COLUMNS + TEE_COLUMNS + RIM_COLUMNS)
            for o in objects:
                median = o["sampleMedian"]
                dense = o.get("denseCheck",{})
                paired = [str(i) for pair in meta.get("wallPairs",[]) if o["id"] in pair["ids"]
                          for i in pair["ids"] if i!=o["id"]]
                check = o.get("steelCheck",o.get("levelCheck",o.get("tileCheck",{})))
                out.writerow([o["id"],o["type"],o["ownerBlock"],*np.round(origin+o["center"],4),
                              round(o["length"],4) if "length" in o else "",round(o["radius"],4) if "radius" in o else "",
                              o["sampleHits"],round(1000*median,2) if median is not None else "",
                              " ".join(o.get("blocks",[]))," ".join(o.get("stationsSeen",[])),
                              check.get("points",""),check.get("common",""),
                              round(check["median"]*1000,2) if check.get("median") is not None else "","да",
                              round(o["area"],3) if "area" in o else "",
                              check.get("checkedCells",""),o.get("footprint",{}).get("occupied",""),
                              " ".join(str(n["id"]) for n in o.get("footprint",{}).get("neighbours",[])),
                              dense.get("added",""),dense.get("area","")," ".join(paired),
                              o.get("footprint",{}).get("pitch",""),
                              " ".join(map(str,o["templateIds"])) if o.get("method")=="steel-gap" else "",
                              o.get("shellId",o.get("topCheck",{}).get("panelId","")),
                              o.get("shellCheck",{}).get("cells",""),o.get("shellCheck",{}).get("shared",""),
                              o.get("orientation","vertical") if o["type"]=="shell" else "",
                              ", ".join(str(c["id"]) for c in o.get("contacts",[]))] + csv_values(o) + tee_fields(o) + rim_fields(o))
        from site_pipes import write_report
        write_report(target("gaps.csv"),objects)
        write_ply(target("ply"),preview,origin,labels[::step],ids[::step])
        for path in Path(tmp).iterdir():
            path.replace(base.parent/path.name)
    print(f'{len(meta["tiles"])} блоков, {len(objects)} элементов, '
          f'{meta["merged"]} объединений, {meta["multiBlock"]} из нескольких блоков')
    print(meta["classes"],meta["assigned"],"точек сопоставлено из",len(points))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--site",action="store_true",help="All RCP stations")
    source.add_argument("--cloud",type=Path,help="Registered LAS/LAZ/PLY/XYZ/TXT, Z up")
    parser.add_argument("--units",choices=("m","mm"),default="m")
    parser.add_argument("--width",type=float,default=20.)
    parser.add_argument("--margin",type=float,default=2.)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--ifc-python",type=Path,default=Path(sys.executable))
    parser.add_argument("--catalog", type=Path, help="Local CAD library directory")
    args = parser.parse_args()
    if not (0<=args.margin<args.width and np.isfinite(args.width)):
        parser.error("Нужно 0 ≤ отступ < ширина блока в метрах")
    if args.site and args.units!="m":
        parser.error("Координаты станций RCP заданы в метрах")
    if args.cloud and args.cloud.resolve()==Path(str(args.out)+".ply").resolve():
        parser.error("Выходной PLY совпадает с исходным файлом")
    start = perf_counter()
    inputs = survey() if args.site else file_points(args.cloud,args.units,args.width)
    points,origin,basis,_,meta = inputs
    objects = assemble(detect(*inputs,args.width,args.margin),points,basis,meta,
                       origin=origin,cloud=args.cloud,units=args.units)
    export(args.out,points,origin,basis,objects,meta,args.ifc_python,args.catalog)
    print(f"Готово за {perf_counter()-start:.1f} с")


if __name__=="__main__":
    main()
