"""Local whole-site project storage and application import (no browser upload)."""
import base64
import io
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np


def data_root(code):
    # For build/mac/OsBIM.app/Contents/Resources/app, keep survey data outside the bundle.
    if len(code.parents)>5 and code.parent.name=="Resources" and code.parents[4].name=="build":
        return code.parents[5]
    return code


ROOT = data_root(Path(__file__).resolve().parent)
FOLDER = ROOT/"build"/"plant"
OUTPUTS = ("Plant.ifc","Plant.csv","Plant.json","Plant.ply")


def available(folder=FOLDER):
    return all((folder/name).is_file() for name in ("source.json","Preview.glb",*OUTPUTS))


def can_build(folder=FOLDER):
    return ((folder/"source.json").is_file() and (folder/"KU2.laz").is_file()
            and any(ROOT.glob("*.rcp")) and any(ROOT.glob("archive-*.zip")))


def read_scene(folder=FOLDER):
    from plyfile import PlyData
    from semantics import display_labels
    meta = json.loads((folder/"source.json").read_text())
    scene = json.loads((folder/"Plant.json").read_text())
    tiling = scene["tiling"]
    if tiling["stations"] != list(meta["stations"]) or tiling["records"] != meta["records"]:
        raise ValueError("Проверьте соответствие облака и модели КУ-2")
    points = PlyData.read(str(folder/"Plant.ply"))["vertex"]
    if len(points)!=tiling["preview"]:
        raise ValueError("Проверьте выборку площадки КУ-2")
    xyz = np.column_stack([points[k] for k in "xyz"])-scene["origin"]
    scene.update(name="KU2",raw=True,plant=True,records=meta["records"],
                 points=base64.b64encode(xyz.astype("<f4").tobytes()).decode("ascii"),
                 semantic=display_labels(points["semantic"]),stations=tiling["stations"],
                 projectStations=meta["total"],missing=meta["missing"])
    return scene


def load(emit,rebuild=False,folder=FOLDER):
    if rebuild:
        if not can_build(folder):
            raise ValueError("Проверьте исходные файлы КУ-2")
        from plant_model import build
        # Geometry checks can take several minutes between progress messages.
        from threading import Event, Lock, Thread
        done, guard = Event(), Lock()
        latest = "Подготовка КУ-2…"
        def progress(text):
            nonlocal latest
            with guard:
                latest = text
                emit("plant",text=text)
        def heartbeat():
            while not done.wait(20):
                try:
                    with guard:
                        emit("plant",text=latest)
                except (ConnectionError,TimeoutError):
                    return
        worker = Thread(target=heartbeat,daemon=True)
        worker.start()
        try:
            build(folder,progress=progress,reread=True)
        finally:
            done.set()
            worker.join()
    if not available(folder):
        raise ValueError("Нужно подготовить локальный проект КУ-2")
    emit("plant",text="Загружаем площадку и модель IFC…")
    scene = read_scene(folder)
    emit("done",scene=scene,ifc=base64.b64encode((folder/"Plant.ifc").read_bytes()).decode("ascii"))


def send_asset(handler,folder=FOLDER):
    """Fixed paths only. Customer data is never served via links or cross-origin requests."""
    if (not handler.local() or handler.headers.get("Origin")!="http://"+handler.headers["Host"]
        or handler.headers.get("X-ScanBIM")!="local" or handler.headers.get("Transfer-Encoding")):
        handler.send_error(403)
        return
    if not available(folder):
        handler.send_error(404)
        return
    if handler.path=="/plant/archive":
        archive = io.BytesIO()
        with ZipFile(archive,"w",ZIP_DEFLATED,compresslevel=2) as z:
            for name in (*OUTPUTS,"source.json"):
                z.write(folder/name,name)
        handler.send(archive.getvalue(),"application/zip")
        return
    if handler.path!="/plant/surface":
        handler.send_error(404)
        return
    path = folder/"Preview.glb"
    with path.open("rb") as stream:
        handler.send_response(200)
        handler.send_header("Content-Type","model/gltf-binary")
        handler.send_header("Content-Length",str(path.stat().st_size))
        handler.send_header("Cache-Control","no-store")
        handler.end_headers()
        shutil.copyfileobj(stream,handler.wfile,1024*1024)
