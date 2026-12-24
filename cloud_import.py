"""Streaming import for the loopback viewer. No user filenames or persistent uploads."""
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from urllib.parse import urlsplit, parse_qs
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
LIMIT = 256 * 1024**2
FORMATS = {"ply", "xyz", "txt", "las", "laz"}
EXAMPLES = {"example": "Track1-S008.ply", "workshop": "Sample-workshop.laz", "vessel": "Sample-vessel.laz"}


def ifc_python():
    local = ROOT / ".venv/bin/python"
    return local if local.is_file() else sys.executable


def copy_input(stream, target, size):
    with target.open("xb") as file:
        while size:
            block = stream.read(min(size, 1024**2))
            if not block:
                raise ValueError("Передача файла прервалась")
            file.write(block)
            size -= len(block)


def process(stream, size, fmt, units, emit, catalog=None, *, mode="detail"):
    if fmt in ("plant","plant-build"):
        from plant_project import load
        return load(emit,fmt=="plant-build")
    from track1 import run
    with tempfile.TemporaryDirectory(prefix="scanbim-") as directory:
        root = Path(directory)
        if fmt in EXAMPLES:
            path = ROOT / EXAMPLES[fmt]
            units = "m"
            if not path.is_file():
                raise ValueError("Пример отсутствует в папке проекта")
        else:
            path = root / ("scan."+fmt)
            copy_input(stream, path, size)
        emit("read")
        # Only the synthetic workshop uses the bundled demonstration catalogue.
        if fmt == "workshop" and catalog is not None and not any(Path(catalog).glob("*.json")):
            from cad_catalog import DEMO_SOURCE, demo_available, import_file
            if demo_available():
                catalog = root / "demo-catalog"
                import_file(DEMO_SOURCE, catalog)
        args = SimpleNamespace(align=None, station=None, cloud=path, units=units,
                               ifc_python=ifc_python(), out=root/"result", mode=mode, catalog=catalog)
        config = run(args, emit)
        emit("pack")
        archive = io.BytesIO()
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=2) as bundle:
            for file in sorted(root.glob("result.*")):
                bundle.write(file, file.name)
        emit("done", scene=config["scenes"]["xyz"], ifc=config["ifc"].get("xyz"),
             archive=base64.b64encode(archive.getbuffer()).decode("ascii"))


def handle_import(handler, lock):
    url = urlsplit(handler.path)
    if url.path not in ("/import", "/catalog"):
        handler.send_error(404)
        return
    port = handler.server.server_port
    host = handler.headers.get("Host", "")
    if (host not in (f"127.0.0.1:{port}", f"localhost:{port}") or
            handler.headers.get("Origin", "http://"+host) != "http://"+host or
            handler.headers.get("X-ScanBIM") != "local"):
        handler.send_error(403)
        return
    args = parse_qs(url.query)
    if url.path == "/catalog":
        handle_catalog(handler, lock, args)
        return
    fmt = args.get("format", [""])[0]
    units = args.get("units", ["m"])[0]
    mode = args.get("mode", ["detail"])[0]
    if fmt in ("plant","plant-build") and handler.headers.get("Origin") != "http://"+host:
        handler.send_error(403)
        return
    if fmt not in FORMATS | EXAMPLES.keys() | {"plant","plant-build"} or units not in {"m","mm"} or mode not in {"fast","detail","structure"}:
        handler.send_error(400)
        return
    try:
        size = int(handler.headers.get("Content-Length", "-1"))
    except ValueError:
        size = -1
    if handler.headers.get("Transfer-Encoding") or size < 0 or (size == 0) != (fmt in EXAMPLES or fmt in ("plant","plant-build")):
        handler.send_error(400)
        return
    if size > LIMIT:
        handler.send_error(413)
        return
    if not lock.acquire(blocking=False):
        handler.send_error(409)
        return

    def send(stage, **fields):
        record = json.dumps(dict(stage=stage, **fields), ensure_ascii=False, allow_nan=False,
                            default=lambda a: a.tolist(), separators=(",",":"))
        handler.wfile.write(record.encode()+b"\n")
        handler.wfile.flush()

    try:
        handler.connection.settimeout(120)
        handler.send_response(200)
        handler.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.close_connection = True
        try:
            from cad_catalog import DEFAULT_CATALOG
            catalog = getattr(handler.server, "catalog_dir", DEFAULT_CATALOG) if args.get("catalog") == ["1"] else None
            process(handler.rfile, size, fmt, units, send, catalog, mode=mode)
        except (ConnectionError, TimeoutError):
            return
        except subprocess.CalledProcessError:
            send("error", message="Ошибка проверки IFC. Проверьте установку IfcOpenShell и журнал сервера.")
        except Exception as exc:
            handler.log_error("Import failed: %s", type(exc).__name__)
            if fmt in ("plant","plant-build"):
                message = str(exc) if isinstance(exc,ValueError) and str(exc).startswith(
                    ("Нужно ", "Недостаточно ", "Проверьте ", "Состав станций")) else (
                    "Не удалось открыть проект КУ-2. Проверьте комплект данных в папке build/plant.")
                return send("error", message=message)
            message = str(exc) if isinstance(exc, ValueError) and str(exc).startswith(("Нужно ", "Недостаточно ", "Выделите ", "Пример ")) else (
                "Не удалось обработать файл. Проверьте формат и координаты XYZ. Текст должен быть без заголовка, с пробелами между числами.")
            send("error", message=message)
    except (ConnectionError, TimeoutError):
        pass
    finally:
        lock.release()


def handle_catalog(handler, lock, args):
    from cad_catalog import DEFAULT_CATALOG, FORMATS as CAD_FORMATS, import_file
    from cad_import import AXES, KINDS

    fmt = args.get("format", [""])[0]
    kind = args.get("kind", [""])[0] or None
    axis = args.get("axis", ["z"])[0]
    source = args.get("name", ["detail." + fmt])[0]
    guid = args.get("guid", [""])[0] or None
    try:
        size = int(handler.headers.get("Content-Length", "-1"))
    except ValueError:
        size = -1
    if (fmt not in CAD_FORMATS or kind not in (*KINDS, None) or axis not in AXES
            or len(source) > 250 or handler.headers.get("Transfer-Encoding") or size <= 0):
        handler.send_error(400)
        return
    if size > 64 * 1024**2:
        handler.send_error(413)
        return
    if not lock.acquire(blocking=False):
        handler.send_error(409)
        return
    try:
        handler.connection.settimeout(120)
        with tempfile.TemporaryDirectory(prefix="scanbim-cad-") as directory:
            path = Path(directory) / ("detail." + fmt)
            copy_input(handler.rfile, path, size)
            catalog = getattr(handler.server, "catalog_dir", DEFAULT_CATALOG)
            result = import_file(path, catalog, kind=kind, axis=axis, guid=guid, source=source)
        status = 200
    except ValueError as exc:
        status, result = 400, dict(error=str(exc))
    except ModuleNotFoundError:
        status, result = 400, dict(error="Установите зависимости IFC и CAD из README.")
    except Exception as exc:
        handler.log_error("CAD import failed: %s", type(exc).__name__)
        status, result = 400, dict(error="Не удалось прочитать CAD-файл. Проверьте формат и геометрию.")
    finally:
        lock.release()
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(payload)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(payload)
