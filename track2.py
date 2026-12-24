"""Drawing-first model builder. Input XY in drawing units, dimensions in mm, IFC in m."""
import argparse
import base64
from collections import Counter
import csv
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import re
import tempfile
from threading import Lock
from urllib.parse import urlsplit, parse_qs
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from drawing_notes import annotate, note
from platform_dxf import ROLES as CLASSES, read_plans

from plant_project import ROOT as survey_root
UI = Path(__file__).resolve().with_name("track2_ui")
ASSEMBLY_SCENE = survey_root / "build/customer-dwg/Assembly.scene"
if not ASSEMBLY_SCENE.is_file():
    ASSEMBLY_SCENE = UI.parent / "drawings/Assembly.scene"
LOCK = Lock()
LIMIT = 16 * 1024**2


def demo():
    import ezdxf
    doc = ezdxf.new("R2010", units=4)
    m = doc.modelspace()
    for layer, color in [("COLUMN", 5), ("BEAM", 7), ("PIPE_219", 3), ("PIPE_325", 1), ("GRID", 8)]:
        doc.layers.add(layer, color=color)

    def line(layer, a, b):
        m.add_line(a, b, dxfattribs={"layer": layer})

    for x in range(0, 12001, 4000):
        line("GRID", (x, -650), (x, 4650))
        for y in (0, 4000):
            m.add_point((x, y), dxfattribs={"layer": "COLUMN"})
            if x:
                line("BEAM", (x-4000, y), (x, y))
        line("BEAM", (x, 0), (x, 4000))
    for y in (0, 4000):
        line("GRID", (-850, y), (12850, y))
    for y in (1000, 2000, 3000):
        line("PIPE_325" if y == 2000 else "PIPE_219", (-700, y), (12700, y))
    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode()


def drawing(data):
    import ezdxf
    from ezdxf import units
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "plan.dxf"
        path.write_bytes(data)
        try:
            doc = ezdxf.readfile(path)
        except Exception as exc:
            raise ValueError("Не удалось прочитать DXF. Проверьте формат файла.") from exc
    plans = read_plans(doc)
    if plans:
        return plans
    from drawing_frames import frames
    steel = frames(doc)
    if steel:
        return steel
    if len(doc.modelspace()) > 5000:
        from drawing_cad import line_sheet
        return line_sheet(doc)
    scale = units.conversion_factor(doc.units, 4) if doc.units in (1, 2, 4, 5, 6) else None
    elements, skipped = [], Counter()

    notes = []
    seen = set()

    def add(layer, start, end=None, radius=0):
        if len(elements) >= 5000:
            raise ValueError("Больше 5000 элементов. Выделите в DXF отдельный участок.")
        if end is not None and math.hypot(start.x-end.x, start.y-end.y) < 1e-10:
            skipped["вертикальные / нулевые"] += 1
            return
        points = (start,) if end is None else (start, end)
        key = (layer.casefold(), tuple(sorted(tuple(v) for v in points)), radius)
        if key in seen:
            skipped["точные дубли"] += 1
            return
        seen.add(key)
        kind = ""
        if end is None:
            if re.search("COLUMN|КОЛОНН", layer, re.I):
                kind = "column"
        elif re.search("PIPE|ТРУБ", layer, re.I):
            kind = "pipe"
        elif re.search("BEAM|БАЛК", layer, re.I):
            kind = "beam"
        diameter = re.fullmatch(r"(?:PIPE|ТРУБА?)[ _-]+[ØФ]?(\d{2,4})", layer, re.I)
        elements.append(dict(layer=layer, a=list(start)[:2], b=list(end)[:2] if end is not None else None,
                             z=start.z, dz=end.z-start.z if end is not None else 0, kind=kind, r=radius, diameter=int(diameter[1]) if diameter else None))

    # Layer 0 inherits the INSERT layer, including inside nested blocks.
    # Do not explode DIMENSION or HATCH into false structural members.
    def primitives(items, parent="0", stack=()):
        for entity in items:
            layer = entity.dxf.layer if entity.dxf.layer != "0" else parent
            if entity.dxftype() != "INSERT":
                yield entity, layer
                continue
            block = entity.dxf.name.casefold()
            if block in stack or len(stack) >= 24 or entity.block() is None:
                raise ValueError("Циклический, отсутствующий или слишком глубоко вложенный блок DXF.")
            refs = entity.multi_insert() if entity.mcount > 1 else (entity,)
            for ref in refs:
                for attr in ref.attribs:
                    yield attr, layer
                yield from primitives(ref.virtual_entities(), layer, stack+(block,))

    for entity, layer in primitives(doc.modelspace()):
        name = entity.dxftype()
        if name in ("TEXT","ATTRIB","MTEXT","DIMENSION"):
            record = note(entity)
            if record and len(notes) < 5000:
                notes.append(record)
            if not record or name == "DIMENSION":
                skipped[name] += 1
        elif name == "LINE":
            add(layer, entity.dxf.start, entity.dxf.end)
        elif name == "LWPOLYLINE" or (name == "POLYLINE" and (entity.is_2d_polyline or entity.is_3d_polyline)):
            for edge in entity.virtual_entities():
                if edge.dxftype() == "LINE":
                    add(layer, edge.dxf.start, edge.dxf.end)
                else:
                    skipped["ARC"] += 1
        elif name == "POINT":
            add(layer, entity.dxf.location)
        elif name == "CIRCLE" and abs(entity.dxf.extrusion.z) > .999999:
            add(layer, entity.ocs().to_wcs(entity.dxf.center), radius=entity.dxf.radius)
        else:
            skipped[name] += 1
    if not elements:
        raise ValueError("Нет поддерживаемых примитивов в пространстве модели DXF.")
    if len(notes)*len(elements) > 4000000:
        raise ValueError("Слишком много подписей для сопоставления. Выделите участок плана.")
    return dict(elements=elements, scale=scale, skipped=skipped, notes=notes,
                unresolved=annotate(elements, notes, scale))


def pdf_page(data, index, rotation=0):
    import pypdfium2 as pdf
    try:
        with pdf.PdfDocument(data) as document:
            if not 0 <= index < len(document):
                raise ValueError
            page = document[index]
            if rotation:
                page.set_rotation((page.get_rotation()+rotation)%360)
            from drawing_pdf import aids, raster_lines
            zoom = 2400/max(page.get_size())
            bitmap = page.render(scale=zoom)
            try:
                extras = aids(page,zoom)
            except Exception:
                # A nonstandard content stream should not prevent manual tracing.
                extras = dict(partial=True,pdfLabels=[],ratios=[],vectorLines=[])
            image = bitmap.to_pil()
            if not extras['vectorLines'] and not extras['pdfLabels']:
                extras.update(raster=True, vectorLines=raster_lines(image))
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            return dict(image=base64.b64encode(buf.getvalue()).decode(), width=round(page.get_width()*zoom,6),
                        height=round(page.get_height()*zoom,6), pages=len(document), scale=None,
                        elements=[], skipped={}, **extras)
    except Exception as exc:
        raise ValueError("Не удалось открыть PDF или выбранный лист.") from exc


def number(value, lower=-1e10, upper=1e10):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not lower <= value <= upper:
        raise ValueError("Проверьте размеры и отметки.")
    return float(value)


def model(plan):
    scale = number(plan["scale"], 1e-8, 1e7)
    if not 1 <= len(plan["elements"]) <= 6000:
        raise ValueError("Нужно от 1 до 6000 элементов.")
    objects = []
    for i, e in enumerate(plan["elements"], 1):
        kind = e["kind"]
        if not kind:
            continue
        if kind not in CLASSES:
            raise ValueError("Неизвестный тип элемента.")
        def xy(key):
            x, y = e[key]
            return [number(x)*scale, number(y)*scale]
        level = number(e["level"], -1e7, 1e7)
        start = np.array([*xy("a"), level])/1000
        if e["b"] is None:
            end = start + [0, 0, number(e["height"], 1, 1e6)/1000]
            x = np.array([1., 0, 0])
        else:
            end = np.array([*xy("b"), level+number(e.get("rise",0),-1e6,1e6)])/1000
            if np.linalg.norm((end-start)[:2]) < 1e-10:
                raise ValueError(f"Элемент {i} — начало и конец оси на плане совпадают.")
        length = float(np.linalg.norm(end-start))
        if not .001 <= length <= 2000:
            raise ValueError(f"Элемент {i} — проверьте масштаб и длину.")
        axis = (end-start)/length
        o = dict(id=i, type=kind, method="drawing", layer=str(e["layer"])[:120],
                 source=str(e["source"])[:240], center=((start+end)/2).tolist(),
                 axis=axis.tolist(), length=length)
        if kind == "pipe":
            o["radius"] = number(e["diameter"], 2, 10000)/2000
        else:
            if e["b"] is not None:
                x = np.cross([0, 0, 1], axis)
                x /= np.linalg.norm(x)
            steel = kind in ("beam", "column")
            width = number(e["width"], 30, 5000)/1000
            depth = number(e["depth"], 30, 5000)/1000
            if steel and "web" in e and "flange" in e:
                web = number(e["web"], .1, 5000)/1000
                flange = number(e["flange"], .1, 2500)/1000
                if web >= width or flange*2 >= depth:
                    raise ValueError(f"Элемент {i} — проверьте толщины двутавра.")
                o.update(web=web, flange=flange)
            o.update(profile="I" if steel else "box",
                     size=[width,depth-(o.get("flange",.01) if steel else 0),length],
                     basis=np.column_stack([x, np.cross(axis, x), axis]).tolist())
        objects.append(o)
    if not objects:
        raise ValueError("Назначьте тип хотя бы одному элементу плана.")
    return dict(name="Track2-Design", units="m", origin=[0, 0, 0], objects=objects)


def adjust(scene, changes):
    result = copy.deepcopy(scene)
    result["name"] = "Track2-PipeReview"
    index = {str(o["id"]): o for o in result["objects"]}
    for key, shift in changes.items():
        o = index[key]
        offset = np.array([number(x, -150, 150) for x in shift])
        if (o["type"] != "pipe" or offset.shape != (3,) or np.linalg.norm(offset) > 150
                or abs(offset @ o["axis"]) > .001):
            raise ValueError("Недопустимая поправка положения трубы.")
        o["center"] = (np.array(o["center"])+offset/1000).tolist()
        o["shiftMM"] = offset.tolist()
        o["source"] += " / reviewed XYZ shift, mm: " + str(offset.round(3).tolist())
    return result


def fused_scene(scene, options):
    """Repeat the fit on export. Only explicitly selected, reproducible shifts may move objects."""
    from fusion_match import evaluate
    result = copy.deepcopy(scene)
    cloud = np.loadtxt(io.StringIO(options["xyz"]), usecols=(0, 1, 2), ndmin=2)
    if options.get("auto") or options.get("additions"):
        cloud, rows, alignment, candidates = evaluate(scene, cloud, options)
        wanted = options.get("additions", [])
        added = [o for o in candidates if o["id"] in wanted]
        if len(added) != len(wanted):
            raise ValueError("Новый элемент не подтверждён. Повторите сверку.")
        if alignment:
            result["alignment"] = alignment
    else:
        from scan_fusion import compare_model
        rows = compare_model(scene, cloud)
        added = []
    tolerance = number(options["toleranceMM"], 0)
    accepted = set(options["accepted"])
    if (any(type(i) is not int for i in accepted)
            or not accepted <= {r["id"] for r in rows if r["valid"]}):
        raise ValueError("Нельзя принять поправку без устойчивой оценки по скану.")
    index = {r["id"]: r for r in rows}
    result["scanSource"] = str(options["name"])[:240]
    for o in result["objects"]:
        row = index.get(o["id"])
        state = "design-only"
        if row:
            state = "insufficient"
            if row["valid"]:
                state = "outside-tolerance" if row["mm"] > tolerance else "within-tolerance"
        applied = o["id"] in accepted
        o["drawingScanCheck"] = dict(row or {}, state=state, accepted=applied, toleranceMM=tolerance)
        if applied:
            o["shiftMM"] = row["shift"]
            o["center"] = (np.array(o["center"])+np.array(row["shift"])/1000).tolist()
    for o in added:
        o["scanSource"] = result["scanSource"]
    result["objects"].extend(added)
    return result


def bundle(plan):
    from ifc_export import export
    scene = model(plan)
    csvbuf = io.StringIO()
    writer = csv.writer(csvbuf, delimiter=";")
    writer.writerow(["ID", "Тип", "Слой", "Длина, м", "Отметка, мм", "Диаметр, мм", "Ширина, мм", "Высота профиля, мм", "Источник", "X1, мм", "Y1, мм", "Z1, мм", "X2, мм", "Y2, мм", "Z2, мм"])
    for o in scene["objects"]:
        e = plan["elements"][o["id"]-1]
        layer = o["layer"]
        if layer.lstrip().startswith(("=", "+", "-", "@")):
            layer = "'" + layer
        center = np.array(o["center"])*1000
        half = np.array(o["axis"])*o["length"]*500
        writer.writerow([o["id"], CLASSES[o["type"]], layer, round(o["length"], 5), e["level"],
                         e["diameter"] if o["type"] == "pipe" else "",
                         *([e["width"], e["depth"]] if o["type"] != "pipe" else ["", ""]), "'" + o["source"],
                         *np.round(center-half, 6), *np.round(center+half, 6)])
    output = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp, ZipFile(output, "w", ZIP_DEFLATED) as z:
        target = Path(tmp) / "design.ifc"
        export(scene, target)
        z.write(target, target.name)
        if plan.get("fusion"):
            fused = fused_scene(scene, plan["fusion"])
            target = Path(tmp) / "fusion.ifc"
            export(fused, target)
            z.write(target, target.name)
            z.writestr("fusion.json", json.dumps(fused, ensure_ascii=False, indent=2))
        elif plan.get("changes"):
            reviewed = adjust(scene, plan["changes"])
            target = Path(tmp) / "reviewed.ifc"
            export(reviewed, target)
            z.write(target, target.name)
            z.writestr("reviewed.json", json.dumps(reviewed, ensure_ascii=False, indent=2))
        if isinstance(plan.get("review"), dict):
            review = dict(plan["review"], scale=plan["scale"], elements=[])
            for i, e in enumerate(plan["elements"], 1):
                evidence = {k:e[k] for k in ("kind","layer","provenance","assumed","conflicts",
                                              "suggestions","projection","edited","pdfEvidence","vector","dwg","cadHandle","web","flange") if k in e}
                review["elements"].append(dict(id=i, **evidence))
            z.writestr("review.json", json.dumps(review, ensure_ascii=False, indent=2))
        z.writestr("schedule.csv", csvbuf.getvalue().encode("utf-8-sig"))
        z.writestr("design.json", json.dumps(scene, ensure_ascii=False, indent=2))
    return output.getvalue()


def sample_cloud():
    """Independent synthetic measurements of the three example runs (metres)."""
    rng = np.random.default_rng(42)
    rows = []
    for y, r, dz in [(1., .1095, .003), (2., .1625, .065), (3., .1095, -.018)]:
        x, angle = np.meshgrid(np.linspace(-.7, 12.7, 160), np.arange(32)*math.pi/16)
        pts = np.stack([x, y+r*np.cos(angle), 3.4+dz+r*np.sin(angle)], axis=-1).reshape(-1, 3)
        rows.extend(pts+rng.normal(0, .001, pts.shape))
    out = io.StringIO()
    np.savetxt(out, rows, fmt="%.5f")
    return out.getvalue().encode()


def platform_cloud():
    """Synthetic test only. The DXF is the baseline; no measurements of the plant."""
    rng = np.random.default_rng(2026)
    parts = drawing((UI.parent / "drawings" / "KU02.dxf").read_bytes())["elements"]
    rows = []
    for e in parts:
        if e["kind"] != "pipe":
            continue
        a, b = np.array(e["a"]), np.array(e["b"])
        side = (b-a)[::-1]*[-1,1]/np.linalg.norm(b-a)
        t, angle = np.meshgrid(np.linspace(.03,.97,80), np.arange(24)*np.pi/12)
        xy = a+(b-a)*t.reshape(-1,1)+side*e["diameter"]/2*np.cos(angle.reshape(-1,1))
        shift = {1450: 65, 4550: -38, 8010: 42}.get(e["level"], 4)
        z = e["level"]+shift+e["diameter"]/2*np.sin(angle.ravel())
        rows.append(np.column_stack([xy,z])+rng.normal(0, .9, (len(z),3)))
    out = io.StringIO()
    np.savetxt(out,np.concatenate(rows)/1000,fmt="%.5f")
    return out.getvalue().encode()


def fusion_example():
    from scan_fusion import sample_frame
    scene = model(drawing((UI.parent / "drawings" / "KU02.dxf").read_bytes()))
    out = io.StringIO()
    np.savetxt(out, sample_frame(scene), fmt="%.5f")
    return platform_cloud()+out.getvalue().encode()


def registration_example():
    """Synthetic additional cylinder, scanner yaw and survey displacement for a blind fit."""
    from fusion_match import rotation
    points = np.loadtxt(io.BytesIO(fusion_example()))
    t, a = np.meshgrid(np.linspace(1., 6., 120), np.arange(32)*np.pi/16)
    extra = np.column_stack([11.6+.125*np.cos(a.ravel()), t.ravel(), 5.3+.125*np.sin(a.ravel())])
    extra += np.random.default_rng(59).normal(0., .001, extra.shape)
    out = io.StringIO()
    np.savetxt(out, np.vstack([points, extra])@rotation(23).T+[8475., 5087., 27.], fmt="%.6f")
    return out.getvalue().encode()


def compare(scene, cloud):
    """Fixed-radius transverse fit for straight pipes in a shared coordinate frame."""
    from scan_fusion import fit_pipe
    if cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all() or len(cloud) < 30:
        raise ValueError("Нужны строки X Y Z в метрах, разделённые пробелами.")
    if len(cloud) > 400000 or len(cloud)*sum(o["type"]=="pipe" for o in scene["objects"]) > 30000000:
        raise ValueError("Выделите меньший участок для сверки.")
    results = [fit_pipe(o, cloud) for o in scene["objects"]
               if o["type"] == "pipe" and abs(o["axis"][2]) <= 1e-8]
    if not results:
        raise ValueError("Сверка доступна для прямых труб. Назначьте на плане оси труб.")
    return results


STATIC = {"/cad.mjs": "cad.mjs", "/customer.js": "customer.js", "/station.mjs": "station.mjs", "/review.mjs": "review.mjs", "/": "drawing.ui", "/style.css": "style.css", "/main.js": "main.js",
          "/three.js": "vendor/three.module.min.js", "/orbit.js": "vendor/OrbitControls.js"}


KM2_DEMO = UI.parent / "drawings" / "KM2.scene"


class Handler(BaseHTTPRequestHandler):
    def send(self, data, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def json(self, data, status=200):
        self.send(json.dumps(data, ensure_ascii=False, allow_nan=False).encode(), "application/json", status)

    def local(self):
        return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")

    def do_GET(self):
        path = urlsplit(self.path).path
        if not self.local():
            self.send_error(403)
        elif path == "/KM2.scene" and KM2_DEMO.is_file():
            self.send(KM2_DEMO.read_bytes(), "application/json")
        elif path == "/assembly":
            self.send((UI / "assembly.ui").read_bytes(), "text/html; charset=utf-8")
        elif path in STATIC:
            mime = {"/": "text/html; charset=utf-8", "/style.css": "text/css"}.get(path, "text/javascript")
            self.send((UI / STATIC[path]).read_bytes(), mime)
        elif path in ("/KU02.dxf", "/KU02.pdf"):
            file = UI.parent / "drawings" / path[1:]
            if not file.is_file():
                self.send_error(404)
                return
            self.send(file.read_bytes(), "application/pdf" if path.endswith(".pdf") else "application/octet-stream")
        elif path == "/rack.dxf":
            self.send(demo(), "application/octet-stream")
        elif path == "/KU02-offset.xyz":
            self.send(registration_example(), "application/octet-stream")
        elif path == "/KU02-frame.xyz":
            self.send(fusion_example(), "application/octet-stream")
        elif path == "/KU02.xyz":
            self.send(platform_cloud(), "application/octet-stream")
        elif path == "/rack.xyz":
            self.send(sample_cloud(), "application/octet-stream")
        else:
            self.send_error(404)

    def customer(self, name):
        import shutil
        if not re.fullmatch(r"(?:index\.json|reference\.zip|[1-9]\d{0,3}\.(?:json|bin|gz))", name):
            self.send_error(404)
            return
        root = UI.parent
        build = root.parents[4] if root.parent.name == "Resources" and len(root.parents)>4 else root/"build"
        file = build/"customer-dwg"/"catalogue"/name
        if not file.is_file():
            self.json({"error":"Локальный каталог DWG не подготовлен. См. README.md."},404)
            return
        with file.open("rb") as stream:
            self.send_response(200)
            self.send_header("Content-Type","application/octet-stream")
            self.send_header("Content-Length",str(file.stat().st_size))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            if file.suffix == ".gz":
                self.send_header("Content-Encoding","gzip")
            self.end_headers()
            shutil.copyfileobj(stream,self.wfile,1024*1024)

    def do_POST(self):
        if (not self.local() or self.headers.get("Origin") != "http://"+self.headers["Host"]
                or self.headers.get("X-Track") != "2" or self.headers.get("Transfer-Encoding")):
            self.send_error(403)
            return
        try:
            self.connection.settimeout(45)
            size = int(self.headers.get("Content-Length", "-1"))
            url = urlsplit(self.path)
            if url.path in ("/Assembly.scene", "/KM2.scene"):
                source = ASSEMBLY_SCENE if url.path == "/Assembly.scene" else KM2_DEMO
                if not source.is_file():
                    return self.send_error(404)
                if size != 1:
                    return self.send_error(400)
                self.rfile.read(size)
                return self.send(source.read_bytes(), "application/json")
            if url.path.startswith("/cad/"):
                return self.customer(url.path[5:])
            limit = 384 * 1024**2 if url.path == "/dwg" else LIMIT
            if not 0 < size <= limit:
                raise ValueError(f"Нужен непустой файл до {limit // 1024**2} МиБ.")
            with LOCK:
                raw = self.rfile.read(size)
                if url.path == "/dwg":
                    from drawing_cad import convert
                    result, parts = convert(raw, drawing)
                    if parts:
                        self.server.cad = (result['cad']['key'], parts)
                    self.json(result)
                elif url.path in ("/cad-export","/cad-align"):
                    from drawing_cad import bundle as cad_bundle
                    req = json.loads(raw) if url.path == "/cad-align" else None
                    key, parts = getattr(self.server, 'cad', (None, None))
                    if not parts or key != (req["key"] if req is not None else raw.decode('ascii')):
                        raise ValueError('Откройте DWG заново перед экспортом.')
                    if req is not None:
                        from cad_alignment import candidates
                        self.json(candidates(parts, req["points"], req["basis"]))
                    else:
                        self.send(cad_bundle(parts, key), "application/zip")
                elif url.path == "/dxf":
                    self.json(drawing(raw))
                elif url.path in ("/pdf", "/ocr"):
                    opts = parse_qs(url.query)
                    index = int(opts.get("page", ["0"])[0])
                    rotation = int(opts.get("rotate", ["0"])[0])
                    if rotation not in (0,90,180,270):
                        raise ValueError("Проверьте угол поворота.")
                    if url.path == '/ocr':
                        from drawing_pdf import scan_text
                        self.json(scan_text(raw,index,rotation))
                    else:
                        self.json(pdf_page(raw,index,rotation))
                elif url.path == "/export":
                    self.send(bundle(json.loads(raw)), "application/zip")
                elif url.path in ("/compare", "/fusion"):
                    plan = json.loads(raw)
                    cloud = np.loadtxt(io.StringIO(plan["xyz"]), usecols=(0, 1, 2), ndmin=2)
                    if url.path == "/fusion":
                        from fusion_match import evaluate
                        cloud, rows, alignment, candidates = evaluate(model(plan), cloud, plan)
                    else:
                        rows = compare(model(plan), cloud)
                        alignment, candidates = None, []
                    self.json(dict(rows=rows, alignment=alignment, candidates=candidates,
                                   points=cloud[::max(1, math.ceil(len(cloud)/25000))].tolist()))
                else:
                    self.send_error(404)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            self.json({"error": str(exc)[:240]}, 400)
        except Exception:
            self.log_error("Track 2 processing failed")
            self.json({"error": "Ошибка обработки. Проверьте файл, размеры и зависимости."}, 500)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        server.serve_forever()
