"""Experimental, read-only XYZ reader for the ADOCT 3.2 layout of this project."""
from dataclasses import dataclass
from pathlib import Path
import struct
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Station:
    name: str
    archive: Path
    member: str
    origin: tuple
    angles: tuple
    declared: int
    count: int


def vector(node, tag):
    return tuple(float(node.find(tag).get(k)) for k in "xyz")


def header(stream):
    data = stream.read(1024)
    if data[:16] != struct.pack("<8sII", b"ADOCT", 3, 2):
        raise ValueError("Ожидается RCS ADOCT 3.2")
    chunks, = struct.unpack_from("<I", data, 297)
    if not 3 <= chunks <= 30:
        raise ValueError("Некорректная таблица секций RCS")
    sections = {}
    for i in range(chunks):
        key, start, size = struct.unpack_from("<QQQ", data, 301 + i * 24)
        sections[key] = start, size
    offset, length = sections[2]
    if not 8 <= length <= 32_000_000 or offset != 98605:
        raise ValueError("Неизвестный формат таблицы блоков")
    stream.seek(offset)
    raw = stream.read(length)
    rows, = struct.unpack_from("<Q", raw)
    if len(raw) != 8 + rows * 368 or not rows:
        raise ValueError("Повреждена таблица блоков")
    dtype = np.dtype([("bounds", "<f8", 12), ("depth", "<u4"),
                      ("count", "<u4"), ("size", "<u4"), ("padding", "V260")])
    table = np.frombuffer(raw, dtype, offset=8)
    start, size = sections[1]
    if table["size"].sum() != size or np.any(table["size"] < table["count"].astype("u8") * 16):
        raise ValueError("Размеры блоков RCS не совпадают")
    return data[227:265].decode(), struct.unpack_from("<Q", data, 216)[0], table, start


def catalog(root):
    project = next(root.glob("*.rcp"), None)
    if project is None:
        return {}, 0
    with ZipFile(project) as source:
        xml = source.read(next(n for n in source.namelist() if n.endswith(".xml")))
    nodes = ElementTree.fromstring(xml).findall("./Nodes/VoxelTreeRunTime")
    index = {v.get("Id"): v for v in nodes}
    available = {}
    for path in sorted(root.glob("*.zip")):
        with ZipFile(path) as source:
            for member in source.namelist():
                if not member.lower().endswith(".rcs"):
                    continue
                with source.open(member) as stream:
                    uid, declared, table, _ = header(stream)
                if uid not in index:
                    continue
                node = index[uid]
                name = node.find("NodeName").get("Value")
                if declared != int(node.find("NumPoints").get("Value")) or vector(node, "Scale") != (1, 1, 1):
                    raise ValueError(f"{name}: проверьте масштаб и число точек RCP")
                available[name] = Station(name, path, member, vector(node, "Translation"),
                                          vector(node, "Rotation"), declared, int(table["count"].sum()))
    return dict(sorted(available.items())), len(nodes)


def _raw_blocks(station, step, verify=False, regions=None):
    """Yield sampled local XYZ and block verification error before rotation."""
    seen = 0
    worst = 0.
    with ZipFile(station.archive) as source, source.open(station.member) as stream:
        _, _, table, start = header(stream)
        stream.seek(start)
        for block in table:
            n = int(block["count"])
            data = stream.read(int(block["size"]))
            if not n:
                continue
            bounds = block["bounds"].reshape(4, 3)
            if regions is not None and not verify:
                # The ZIP stream still advances, but irrelevant blocks need no XYZ decoding.
                if not any((bounds[3]+.002>=lo).all() and (bounds[2]-.002<=hi).all()
                           for lo,hi in regions):
                    seen += n
                    continue
            # Last n records are 16 bytes each. Low 54 bits encode XYZ in mm.
            words = np.ndarray((n,), "<u8", data, len(data) - n * 16, (16,))
            selected = slice((-seen) % step, None, step)
            seen += n
            if not verify:
                words = words[selected]
            if not len(words):
                continue
            xyz = np.column_stack([(words >> shift) & 0x3ffff for shift in (0, 18, 36)])
            xyz = xyz * .001 + bounds[0]
            if not np.isfinite(xyz).all() or (xyz < bounds[2] - .002).any() or (xyz > bounds[3] + .002).any():
                raise ValueError(f"{station.name}: координаты вне блока, проверьте формат RCS")
            if verify:
                extents = np.array([xyz.min(0), xyz.max(0)])
                worst = max(worst, float(np.abs(extents - bounds[2:]).max()))
                xyz = xyz[selected]
            yield xyz, worst
        if verify:
            while stream.read(1024 * 1024):
                pass  # Also verify ZIP CRC.
    if seen != station.count:
        raise ValueError("Изменился исходный файл")


def station_blocks(station, batch=200000, regions=None):
    """Coalesce RCS blocks, optionally skipping those outside sensor-local boxes."""
    parts, rows = [], 0
    for xyz,_ in _raw_blocks(station,1,regions=regions):
        parts.append(xyz)
        rows += len(xyz)
        if rows >= batch:
            yield np.concatenate(parts)
            parts, rows = [], 0
    if parts:
        yield np.concatenate(parts)


def read_cloud(station, limit=350_000, verify=False):
    step = max(1, (station.count + limit - 1) // limit)
    parts = []
    worst = 0.
    for xyz,worst in _raw_blocks(station,step,verify):
        parts.append(xyz)
    rotation = Rotation.from_euler("xyz", station.angles, degrees=True)
    return rotation.apply(np.concatenate(parts)), worst


if __name__ == "__main__":
    import sys
    stations, total = catalog(Path(__file__).parent)
    print(f"{len(stations)} / {total} | RCP {sum(s.declared for s in stations.values())} | RCS {sum(s.count for s in stations.values())}")
    if "--verify" in sys.argv:
        for station in stations.values():
            try:
                cloud, error = read_cloud(station, 1000, verify=True)
                print(station.name, station.count, round(error, 6), flush=True)
            except Exception as exc:
                print(station.name, "ERROR", exc, flush=True)
