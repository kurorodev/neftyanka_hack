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
EXAMPLES = {"example": "Track1-S008.ply", "workshop": "Sample-workshop.laz"}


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


def process(stream, size, fmt, units, emit, *, mode="detail"):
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
        args = SimpleNamespace(align=None, station=None, cloud=path, units=units,
                               ifc_python=ifc_python(), out=root/"result", mode=mode)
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
    if url.path != "/import":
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
    fmt = args.get("format", [""])[0]
    units = args.get("units", ["m"])[0]
    mode = args.get("mode", ["detail"])[0]
    if fmt in ("plant","plant-build") and handler.headers.get("Origin") != "http://"+host:
        handler.send_error(403)
        return
    if fmt not in FORMATS | EXAMPLES.keys() | {"plant","plant-build"} or units not in {"m","mm"} or mode not in {"fast","detail"}:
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
            process(handler.rfile, size, fmt, units, send, mode=mode)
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
