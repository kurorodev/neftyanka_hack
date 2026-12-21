"""Read one station at a time. SGP layout inferred from the supplied cache."""
import argparse
import struct
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def stations(archive):
    with ZipFile(archive) as source:
        return sorted(name for name in source.namelist() if name.lower().endswith(".sgp"))


def read_station(archive, name):
    with ZipFile(archive) as source:
        if not name.lower().endswith(".sgp") or source.getinfo(name).file_size > 96 * 1024**2:
            raise ValueError("Ожидается станция SGP размером до 96 МиБ")
        data = source.read(name)
    version, groups = struct.unpack_from("<QQ", data)
    offset = 16 + groups * 160
    if version != 0 or not groups or offset + 8 > len(data):
        raise ValueError("Неизвестный заголовок SGP")
    boxes = np.ndarray((groups, 9), "<f8", data, 16, (160, 8))
    count, = struct.unpack_from("<Q", data, offset)
    offset += 8
    if not count or count * 56 > len(data) - offset:
        raise ValueError("Некорректное число записей SGP")
    points = np.empty((count, 3))
    parent = np.empty(count, dtype=np.uint32)
    # XYZ, six covariance-like floats, parent ID and variable list of indices.
    record = struct.Struct("<3d24xII")
    for i in range(count):
        x, y, z, parent[i], size = record.unpack_from(data, offset)
        points[i] = x, y, z
        offset += record.size + size * 4
    if offset != len(data) or parent.max() >= groups:
        raise ValueError("Нарушена структура SGP")
    if not (np.isfinite(points).all() and
            (points >= boxes[parent, 3:6] - 1e-6).all() and
            (points <= boxes[parent, 6:9] + 1e-6).all()):
        raise ValueError("Координаты вне границ групп SGP")
    return points


def analyze(archive):
    with ZipFile(archive) as source:
        files = [f for f in source.infolist() if not f.is_dir()]
        print(len(files), "files,", sum(f.file_size for f in files), "bytes")
        print(Counter(Path(f.filename).suffix for f in files))
    counts = []
    for name in stations(archive):
        xyz = read_station(archive, name)
        counts.append(len(xyz))
        print(Path(name).stem[:8], len(xyz), xyz.min(0).round(2), xyz.max(0).round(2),
              "within 10:", (np.linalg.norm(xyz, axis=1) < 10).sum())
    if counts:
        print("Stations, total, min, median, max:", len(counts), sum(counts),
              min(counts), np.median(counts), max(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    analyze(parser.parse_args().archive)
