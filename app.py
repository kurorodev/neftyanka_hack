"""Local Scan-to-BIM viewer and portable demo builder."""
import argparse
import base64
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit, parse_qs

import numpy as np

from geometry import reconstruct
from assembly import block_cloud, block_parts, combine, prepare, station_parts
from overview import build
from recap import catalog, read_cloud
from skin import pack_surface, site_surface, triangulate

ROOT = Path(__file__).resolve().parent
STATIONS, TOTAL = catalog(ROOT)
LOCK = Lock()
STATUS = {"text": "", "app": "ScanBIM"}
WEIGHTS = ROOT / "section.pt"


def pack(points):
    return base64.b64encode(np.ascontiguousarray(points, dtype="<f4")).decode("ascii")


def json_bytes(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                      default=lambda value: value.tolist()).encode()


def progress(message):
    STATUS["text"] = message


def site(model):
    cloud = build(STATIONS, progress)
    origin = np.round(np.median(cloud, axis=0))
    cloud -= origin
    cell = .65
    grid = np.floor(cloud / cell).astype(np.int32)
    grid -= grid.min(0)
    dimensions = tuple(grid.max(0) + 1)
    keys = np.ravel_multi_index(grid.T, dimensions)
    occupied, counts = np.unique(keys, return_counts=True)
    corners = np.column_stack(np.unravel_index(occupied[counts >= 3], dimensions))
    centers = (corners + .5 + np.floor(cloud.min(0) / cell)) * cell
    prepare(STATIONS, progress)
    progress("Объединение элементов площадки")
    objects = combine(list(station_parts(STATIONS.values(), origin, model)))
    progress("Оболочка площадки")
    return dict(name="site", units="m", origin=origin, basis=np.eye(3), cell=cell, surface=site_surface(cloud),
                stations=list(STATIONS), records=sum(s.count for s in STATIONS.values()),
                sampled=len(cloud), points=pack(cloud[::max(1, int(np.ceil(len(cloud) / 300000)))]),
                voxels=pack(centers), objects=objects, neural=model is not None)


@lru_cache(maxsize=1)
def building_geometry():
    cloud, meshes, sources, basis = block_cloud(STATIONS, progress)
    return cloud, pack_surface(meshes), sources, basis


def building(model):
    points, surface, sources, basis = building_geometry()
    origin = STATIONS["S095"].origin
    progress("Сопоставление труб и поверхностей")
    objects = block_parts(points, sources, origin, model, basis)
    return dict(name="building", units="m", origin=origin, basis=basis, surface=surface,
                stations=[s.name for s in sources], records=sum(s.count for s in sources),
                sampled=len(points), points=pack(points[::max(1, int(np.ceil(len(points) / 250000)))]),
                objects=objects, neural=model is not None)


def neighborhood(name, group, radius):
    anchor = STATIONS[name]
    sources = [anchor]
    if group:
        def distance(s):
            return np.linalg.norm(np.subtract(s.origin, anchor.origin))
        nearby = [s for s in STATIONS.values() if s != anchor and s.count > 10000 and distance(s) <= radius * 1.6]
        sources.extend(sorted(nearby, key=distance)[:4])
    parts, meshes = [], []
    for s in sources:
        progress(f"Чтение {s.name}")
        xyz, _ = read_cloud(s, limit=200000 if s == anchor else 95000)
        offset = np.subtract(s.origin, anchor.origin)
        local = xyz[np.linalg.norm(xyz + offset, axis=1) <= radius]
        vertices, triangles = triangulate(local, 512 if s == anchor else 320)
        meshes.append((vertices + offset, triangles))
        parts.append(local + offset)
    points = np.concatenate(parts)
    if len(points) > 250000:
        points = np.random.default_rng(42).choice(points, 250000, replace=False)
    return points, sources, pack_surface(meshes)


@lru_cache(maxsize=1)
def network(stamp):
    if not stamp:
        return None
    from generator import load_model
    return load_model()


@lru_cache(maxsize=5)
def scene(name, group=False, radius=10, stamp=0, with_bends=True):
    if name == "site":
        return site(network(stamp))
    if name == "building":
        result = building(network(stamp))
        if with_bends:
            from bends import connect
            progress("Подгонка отводов по скану")
            connect(result["objects"], np.asarray(building_geometry()[0], dtype="f4"))
        return result
    points, sources, surface = neighborhood(name, group, radius)
    if len(points) == 0:
        raise ValueError("В радиусе нет точек. Увеличьте радиус.")
    progress("Поиск труб и плоскостей")
    objects, basis = reconstruct(points, network(stamp))
    return dict(name=name, units="m", origin=sources[0].origin, basis=basis, radius=radius,
                stations=[s.name for s in sources], records=sum(s.count for s in sources),
                sampled=len(points), points=pack(points), surface=surface, objects=objects, neural=bool(stamp))


def generate(name, group=False, radius=10, *, with_bends=True):
    with LOCK:
        try:
            return scene(name, group, radius, WEIGHTS.stat().st_mtime_ns if WEIGHTS.is_file() else 0, with_bends)
        finally:
            progress("")


def page(embedded=None):
    info = dict(total=TOTAL, stations={name: s.count for name, s in STATIONS.items()}, scenes=embedded)
    if embedded is None:
        info.update(local=True, example=(ROOT/"Track1-S008.ply").is_file(),
                    workshop=(ROOT/"Sample-workshop.laz").is_file(),
                    siteReview=(ROOT/"Track1-Site.html").is_file(),
                    frameReview=(ROOT/"Track1-Frame.html").is_file(),
                    review=(ROOT/"Track1-Registered.html").is_file())
    html = (ROOT / "viewer.html").read_text(encoding="utf-8")
    config = json_bytes(info).decode().replace("<", r"\u003c")
    return html.replace("/*CONFIG*/null", config).encode()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        from cloud_import import handle_import
        handle_import(self, LOCK)

    def do_GET(self):
        url = urlsplit(self.path)
        args = parse_qs(url.query)
        mime = "application/json"
        status = 200
        try:
            if url.path == "/":
                payload = page()
                mime = "text/html"
            elif url.path == "/blocks" and (ROOT/"Track1-Site.html").is_file():
                payload = (ROOT/"Track1-Site.html").read_bytes()
                mime = "text/html"
            elif url.path == "/frame" and (ROOT/"Track1-Frame.html").is_file():
                payload = (ROOT/"Track1-Frame.html").read_bytes()
                mime = "text/html"
            elif url.path == "/review" and (ROOT/"Track1-Registered.html").is_file():
                payload = (ROOT/"Track1-Registered.html").read_bytes()
                mime = "text/html"
            elif url.path == "/status":
                payload = json_bytes(STATUS)
            elif url.path == "/catalog":
                if self.headers.get("Host") not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
                    self.send_error(403)
                    return
                from cad_catalog import DEFAULT_CATALOG, demo_available, load_catalog, public_part
                directory = getattr(self.server, "catalog_dir", DEFAULT_CATALOG)
                payload = json_bytes(dict(parts=[public_part(p) for p in load_catalog(directory)], demoAvailable=demo_available()))
            elif url.path == "/scene":
                name = args.get("id", ["site"])[0]
                radius = int(args.get("radius", ["10"])[0])
                overview = (name == "site" and bool(STATIONS)) or (name == "building" and "S095" in STATIONS)
                if (not overview and name not in STATIONS) or radius not in (5, 10, 20, 40):
                    raise ValueError("Проверьте станцию и радиус")
                payload = json_bytes(generate(name, args.get("group") == ["1"], radius))
            else:
                self.send_error(404)
                return
        except Exception as exc:
            status = 400
            payload = json_bytes(dict(error=str(exc)))
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--catalog", type=Path, default=ROOT/"cad_library", help="Local CAD library directory")
    parser.add_argument("--open", action="store_true", help="Открыть загрузку облака в браузере")
    options = parser.parse_args()
    if options.demo and not STATIONS:
        parser.error("Положите RCP и ZIP со станциями RCS рядом с app.py")
    if options.demo:
        scenes = {}
        if "S095" in STATIONS:
            scenes["building"] = generate("building")
        scenes["site"] = generate("site")
        for name in ("S008", "S019"):
            if name in STATIONS:
                scenes[name] = generate(name, name == "S019")
        (ROOT / "ScanBIM.html").write_bytes(page(scenes))
    else:
        with ThreadingHTTPServer(("127.0.0.1", options.port), Handler) as server:
            server.catalog_dir = options.catalog
            address = f"http://127.0.0.1:{server.server_port}"
            print(address, flush=True)
            if options.open:
                import webbrowser
                webbrowser.open(address+"/?import=1")
            server.serve_forever()
