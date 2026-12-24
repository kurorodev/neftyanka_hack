"""One-command Track 1 demonstration using measured points, without a prepared model."""
from time import perf_counter
START = perf_counter()
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree

from bends import connect
from planar import is_panel
from scan_support import coverage
from scan_to_bim import ROOT, reconstruct_local, scene_config
from semantics import CLASSES, assign, write_ply
from scan_context import appearance, preview_points
from cad_matching import CAD_COLUMNS, csv_values
from tees import CSV_COLUMNS as TEE_COLUMNS, csv_fields as tee_fields
from flanges import CSV_COLUMNS as RIM_COLUMNS, csv_fields as rim_fields

LIMIT = 400000


# Extra density is used only for surface measurements, not for rendering or pipe fitting.
SURFACE_LIMIT = 2400000
SURFACE_TILE = 8.


def surface_points(path,units,origin,points,total,sampled):
    """Keep the original project origin, including when sampling large files by XY blocks."""
    if total<=sampled:
        return points
    if total<=SURFACE_LIMIT:
        from dense_planes import files_xyz
        dense = np.concatenate(list(files_xyz(path,units)))
        dense -= origin
    else:
        from site_tiles import file_points
        dense,offset,_,_,_ = file_points(path,units,SURFACE_TILE,max_points=SURFACE_LIMIT,
                                        core_limit=SURFACE_LIMIT)
        dense += offset-origin
    # Outliers absent from the preview must not enlarge the reconstruction bounds.
    low,high = points.min(0)-.25,points.max(0)+.25
    keep = ((dense>=low)&(dense<=high)).all(1)
    return dense if keep.all() else dense[keep]


def extend_surfaces(objects,points,origin,basis,path):
    from site_planes import add_levels
    # An unconfirmed outline is only a display candidate. It cannot veto measured cells.
    confirmed = [o for o in objects if o["type"]=="pipe" or is_panel(o)]
    before = len(confirmed)
    meta = {}
    add_levels(confirmed,points,origin,basis,meta,cloud=path,fine=True,
               first_id=max((o["id"] for o in objects),default=0)+1)
    extra = confirmed[before:]
    if extra:
        # Keep the original candidates for inspection, in their own optional layers.
        for o in objects:
            if o["type"] in ("wall","slab") and not is_panel(o):
                o["previewOnly"] = True
        objects.extend(extra)
    return meta


def external(path, units):
    suffix = path.suffix.lower()
    if suffix in (".las", ".laz"):
        import laspy
        with laspy.open(path) as src:
            total = src.header.point_count
            if total < 100:
                raise ValueError("Недостаточно точек")
            step = max(1, (total + LIMIT-1)//LIMIT)
            blocks = []
            offset = 0
            for block in src.chunk_iterator(200000):
                pick = slice((-offset) % step, None, step)
                blocks.append(np.column_stack([getattr(block, k)[pick] for k in "xyz"]))
                offset += len(block)
            points = np.concatenate(blocks)
    elif suffix == ".ply":
        from plyfile import PlyData
        verts = PlyData.read(str(path))["vertex"].data
        total = len(verts)
        step = max(1, (total+LIMIT-1)//LIMIT)
        points = np.column_stack([verts[k][::step] for k in "xyz"])
    elif suffix in (".xyz", ".txt"):
        points = np.loadtxt(path, usecols=(0,1,2), ndmin=2)
        total = len(points)
        points = points[::max(1, (total+LIMIT-1)//LIMIT)]
    else:
        raise ValueError("Нужен LAS, LAZ, PLY или текстовый XYZ")
    points = np.array(points, dtype="f8", copy=True)
    if units == "mm":
        points *= .001
    if not np.isfinite(points).all() or len(points)<100:
        raise ValueError("Нужно не менее 100 конечных точек")
    origin = np.round(np.median(points, axis=0))
    return points-origin, origin, int(total)


def station_scan(name):
    from recap import catalog, read_cloud
    station = catalog(ROOT)[0][name]
    cloud, _ = read_cloud(station, limit=200000)
    return cloud[np.linalg.norm(cloud, axis=1) <= 10], station.origin, station.count


def clean(points):
    if len(points)<100:
        raise ValueError("Недостаточно точек")
    # Keep sparse surfaces. Remove isolated points only when their eighth
    # neighbour is both far away absolutely and atypical for the scan.
    d = cKDTree(points).query(points, k=[9], workers=4)[0][:,0]
    median = np.median(d)
    threshold = max(.25, median + 8*1.4826*np.median(abs(d-median)))
    points = points[d <= threshold]
    if len(points) < 100 or np.max(np.ptp(points, axis=0)) > 250:
        raise ValueError("Выделите участок до 250 м и проверьте единицы координат")
    return points, float(threshold)


def run(args, emit=None):
    timing = {}
    started = START if emit is None else perf_counter()
    last = started
    def mark(name):
        nonlocal last
        now = perf_counter()
        timing[name] = round(now-last, 3)
        print(f"{name} · {timing[name]:.3f} с", flush=True)
        last = now

    def dest(suffix):
        return Path(str(args.out)+suffix)

    reports, previews = [], []
    if args.align:
        from registration import register_inputs
        name = args.station or args.cloud.stem
        points, origin, total, reports, previews = register_inputs(args, external, ROOT)
    elif args.station:
        name = args.station
        points, origin, total = station_scan(name)
    else:
        name = args.cloud.stem
        points, origin, total = external(args.cloud, args.units)
    sampled = len(points)
    mark("Запуск, чтение и совмещение" if reports else "Запуск и чтение")
    if emit:
        emit("filter")
    points, threshold = clean(points)
    mark("Фильтрация")
    display = preview_points(points)
    if emit:
        import base64
        emit("preview", scene=dict(name="xyz", stations=[name], raw=True, units="m",
             origin=origin, basis=np.eye(3), objects=[], records=total, sampled=len(points),
             points=base64.b64encode(np.ascontiguousarray(display, dtype="<f4")).decode("ascii")))
    patches = appearance(display)
    mark("Общий вид скана")
    if emit:
        emit("context", patches=patches)
    flange_seeds = []
    raw, _ = reconstruct_local(name, points, origin, planes=True, flange_seeds=flange_seeds,
                               estimate_up=bool(args.cloud and args.align),
                               vote_budget=120000 if reports else 60000)
    objects = [o for o in raw["objects"] if o["type"]!="member"]
    connect(objects, points)
    mark("Поиск объектов")
    from dense_planes import refine, source_blocks
    if emit and total > sampled:
        emit("refine")
    blocks = source_blocks(args,reports,ROOT,origin) if total > sampled else (points,)
    from repeated_steel import SteelSample
    steel_sample = SteelSample() if len(flange_seeds)>=2 else None
    detail = refine(objects,blocks,raw["basis"],steel_sample)
    mark("Плоскости и выборка для каркаса")
    frame_detail = steel_sample.complete(objects,flange_seeds,raw["basis"]) if steel_sample else dict(sampled=0,added=0)
    mark("Повторяющиеся профили")
    from steel_gaps import intervals, context_points, inspect
    gaps = list(intervals(objects))
    name_extra = getattr(args,"steel_context",None)
    extra = picks = None
    evidence = steel_sample.parts[0][1] @ raw["basis"].T if gaps and steel_sample and steel_sample.rows else points
    if name_extra=="auto":
        if not args.station:
            raise ValueError("Автоподбор доступен для станций одного проекта RCP")
        from recap import catalog
        from station_choice import select
        used = {args.station,*(args.align or [])}
        picks,extra,frame_detail["context"] = select(catalog(ROOT)[0],used,origin,gaps,evidence)
    elif name_extra:
        from recap import catalog
        stations = catalog(ROOT)[0]
        if not args.station or name_extra not in stations or name_extra in [args.station,*(args.align or [])]:
            raise ValueError("Для уточнения нужна другая станция того же проекта RCP")
        st = stations[name_extra]
        extra = context_points(st,origin,gaps)
        frame_detail["context"] = dict(station=name_extra,records=st.count,points=len(extra),placement="RCP")
    if gaps:
        inspect(objects,evidence,gaps,extra,name_extra,picks=picks)
    del evidence
    del steel_sample
    if extra is not None and len(extra):
        points = np.vstack([points,extra])
        patches = appearance(preview_points(points))
    mark("Проверка разрывов каркаса")
    mode = getattr(args,"mode","detail")
    surface_grid = None
    if mode in ("detail","structure") and args.cloud and not args.align:
        from continuity import add_runs,frame_draft
        from scan_mesh import reference
        dense = surface_points(args.cloud,args.units,origin,points,total,sampled)
        if len(dense)>=(10000 if mode=="structure" else 100000):
            def progress(index,count):
                if emit:
                    emit("blocks",index=index,count=count)
            raw["tileRuns"] = add_runs(objects,dense,raw["basis"],progress=progress)
            mark("Поиск труб по блокам")
        if emit and total>sampled:
            emit("surfaces")
        surface_grid = extend_surfaces(objects,dense,origin,raw["basis"],args.cloud)
        if gaps:
            raw["frameDraft"] = frame_draft(objects,gaps,dense)
        if len(dense)>=(10000 if mode=="structure" else 100000):
            if emit:
                emit("assembly")
            if mode=="structure":
                from scan_contours import build_layout
                from scan_structure import structure
                layout = build_layout(dense,raw["basis"])
                group = structure(dense,raw["basis"],objects,layout)
                if group:
                    raw["structure"] = group
            else:
                from scan_layout import build_layout
                layout = build_layout(dense,raw["basis"],objects,raw.get("frameDraft",[]))
            if layout:
                raw["layout"] = layout
            surface = reference(dense,raw["basis"],objects)
            if surface:
                raw["surface"] = surface
        del dense
        mark("Проверка стен и горизонтальных поверхностей")
    from equipment import inspect as inspect_equipment
    inspect_equipment(objects,points)
    if args.cloud and not args.align and total>sampled:
        from site_bends import recover
        report = recover(objects,origin,cloud=args.cloud,units=args.units)
        if report:
            raw["bendAudit"] = report
    from tees import recover as recover_tees
    original = args.cloud if args.cloud and not args.align and total>sampled else None
    report = recover_tees(objects,origin,cloud=original,units=args.units,points=points)
    if report:
        raw["teeAudit"] = report
    from flanges import recover as recover_rims
    report = recover_rims(objects,origin,cloud=original,units=args.units,points=points)
    if report:
        raw["rimAudit"] = report
    raw["frameGaps"] = gaps
    frame_detail["gaps"] = len(gaps)
    frame_detail["recoveredLength"] = round(float(sum(o["length"] for o in objects if o["method"]=="steel-gap")),4)
    data = json.loads(json.dumps(dict(raw, objects=objects), default=lambda a:a.tolist(), allow_nan=False))
    objects = data["objects"]
    members = [o for o in objects if o["type"] in ("pipe", "column", "beam")]
    planes = [o for o in objects if o.get("footprint",{}).get("broad")]
    panels = [o for o in planes if is_panel(o)]
    has_ifc = bool(panels or members) or any(o["type"] in ("shell","tee","housing") for o in objects)
    if emit:
        emit("objects", objects=objects, basis=data["basis"], neural=data["neural"])
    exportable = has_ifc or any(data.get(k) for k in ("layout","structure","surface"))
    if not exportable and not emit:
        raise ValueError("Не обнаружены трубы, профили, проверенные плоскости или цилиндрические поверхности для IFC. Проверьте участок и единицы.")
    for o, info in zip(members, coverage(points.astype("f4"), members), strict=True):
        info.pop("id")
        o["scanCheck"] = info
    ifc_hits = np.zeros(len(points),dtype=bool)
    ids, labels, errors = assign(points, objects, data["basis"],ifc_hits=ifc_hits)
    if getattr(args, "catalog", None) is not None:
        from cad_matching import apply_catalog
        if emit:
            emit("catalog")
        data["catalog"] = apply_catalog(objects, points, ids, args.catalog)
        mark("Подбор CAD-деталей")
    write_ply(dest(".ply"), points, origin, labels, ids)
    mark("Разметка, проверка и PLY")
    summary = dict(source=name, records=total, sampled=sampled, filtered=len(points),
                   filterDistance=threshold, classes=dict(zip(CLASSES, np.bincount(labels, minlength=len(CLASSES)).tolist())),
                   objects=dict(Counter(o["type"] for o in objects)), seconds=timing)
    summary["ifcCoverage"] = dict(hits=int(ifc_hits.sum()),total=len(points))
    summary["steelRefinement"] = frame_detail
    summary["architecture"] = dict(refinement=detail, visible=len(planes), exported=len(panels),
                                   exportedArea=round(sum(o["area"] for o in panels),3))
    if surface_grid is not None:
        summary["architecture"]["grid"] = surface_grid
    if reports:
        summary["registration"] = reports
    data.update(status="unverified candidates", run=summary)
    with dest(".csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["ID","Класс","X, м","Y, м","Z, м","Точек класса на объекте","Медиана, мм","P90, мм","В IFC","Наружный диаметр, мм","Длина или видимая высота, м","Дуга поверхности, °","Площадь плоскости, м²","Примыкания ID","Добавлено по точкам, м²","Опорных точек в новых ячейках","Профили по краям зазора","Дополнительная станция","Связанный элемент ёмкости","Ячеек цилиндра из 240","Ось цилиндра","Геометрические примыкания ID"] + CAD_COLUMNS + TEE_COLUMNS + RIM_COLUMNS)
        for o in objects:
            e = errors[ids==o["id"]]*1000
            values = np.round(np.percentile(e,[50,90]),3) if len(e) else ["",""]
            writer.writerow([o["id"],o["type"],*np.round(np.add(o["center"],origin),5),len(e),*values,
                             "нет" if o["type"] in ("wall","slab") and not is_panel(o) else "да",
                             round(2000*o["radius"],2) if "radius" in o else "",
                             round(o["length"],4) if "length" in o else "",
                             round(np.rad2deg(o["sweep"]),2) if o["type"] in ("shell","housing") else "",
                             round(o["area"],4) if "footprint" in o else "",
                             ", ".join(str(n["id"]) for n in o.get("footprint",{}).get("neighbours",[])),
                             round(o["footprint"]["addedArea"],4) if o.get("footprint",{}).get("addedCells") else "",
                             o.get("footprint",{}).get("extraSupport",""),
                             ", ".join(map(str,o["templateIds"])) if o["method"]=="steel-gap" else "",
                             o.get("contextStation",""),o.get("shellId",o.get("topCheck",{}).get("panelId","")),
                             o.get("shellCheck",{}).get("cells",""),
                             o.get("orientation","vertical") if o["type"]=="shell" else "",
                             ", ".join(str(c["id"]) for c in o.get("contacts",[]))] + csv_values(o) + tee_fields(o) + rim_fields(o))
    def save():
        dest(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),encoding="utf-8")
    save()
    if emit:
        emit("export", hasIfc=has_ifc)
    if exportable:
        subprocess.run([args.ifc_python, "-B", "-X", "utf8", ROOT/"ifc_export.py", dest(".json"), dest(".ifc")],
                       check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    mark("Ведомость, IFC и проверка" if has_ifc else "Ведомость")
    summary["processingSeconds"] = round(perf_counter()-started,3)
    config = scene_config(data, points, dest(".ifc") if has_ifc else None,
                        labels=labels, previews=previews, patches=patches)
    mark("Подготовка сцены")
    summary["elapsed"] = round(perf_counter()-started,3)
    save()
    if emit:
        return config
    print(json.dumps(summary,ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--station", help="Имя станции RCP, например S008")
    source.add_argument("--cloud", type=Path, help="Опорный скан XYZ, LAS, LAZ или PLY")
    parser.add_argument("--steel-context",help="Станция RCP для проверки зазоров между двутаврами или auto для подбора по каждому зазору")
    parser.add_argument("--align", nargs="+", help="Дополнительные станции или файлы для совмещения с первым сканом")
    parser.add_argument("--units", choices=("m","mm"),default="m")
    parser.add_argument("--mode",choices=("fast","detail","structure"),default="detail",help="Дополнительный поиск поверхностей для одиночного файла")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--ifc-python",type=Path,default=sys.executable)
    parser.add_argument("--catalog", type=Path, help="Local CAD library directory")
    args = parser.parse_args()
    if args.cloud and Path(str(args.out)+".ply").resolve() in [args.cloud.resolve(), *[Path(p).resolve() for p in args.align or []]]:
        parser.error("Укажите другой --out, чтобы сохранить входной PLY")
    run(args)
