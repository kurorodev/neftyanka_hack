"""Consolidate registered RCS stations as one LAZ, preserving the point source ID."""
from pathlib import Path
import json
import re
from time import perf_counter
from xml.etree import ElementTree
from zipfile import ZipFile

import laspy
import numpy as np
from scipy.spatial.transform import Rotation

from recap import catalog, station_blocks

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "build" / "plant"


def source_id(name):
    match = re.fullmatch(r"S(\d+)", name)
    if not match or not 1 <= int(match[1]) <= 65535:
        raise ValueError(f"Недопустимый номер станции {name}")
    return int(match[1])


def registered(station):
    rotation = Rotation.from_euler("xyz", station.angles, degrees=True)
    for block in station_blocks(station, batch=500000):
        yield rotation.apply(block) + station.origin


def consolidate(root=ROOT, dest=DEST):
    start = perf_counter()
    stations, total = catalog(root)
    if not stations or len({source_id(s) for s in stations}) != len(stations):
        raise ValueError("Нет станций или их номера повторяются")
    with ZipFile(next(root.glob("*.rcp"))) as z:
        xml = ElementTree.fromstring(z.read(next(n for n in z.namelist() if n.endswith(".xml"))))
    names = {node.find("NodeName").get("Value") for node in xml.findall("./Nodes/VoxelTreeRunTime")}
    manifest = dict(total=total, missing=sorted(names-set(stations)), stations={}, units="m")
    dest.mkdir(parents=True, exist_ok=True)
    header = laspy.LasHeader(point_format=0, version="1.2")
    header.offsets = np.round(np.median([s.origin for s in stations.values()], axis=0))
    header.scales = np.full(3, .0001)
    target = dest/"KU2.laz"
    tmp = dest/"KU2.partial.laz"
    samples = dest/"samples"
    samples.mkdir(exist_ok=True)
    count = 0
    with laspy.open(tmp, mode="w", header=header) as writer:
        for i,(name,st) in enumerate(stations.items(),1):
            n = 0
            preview = []
            for xyz in registered(st):
                records = laspy.ScaleAwarePointRecord.zeros(len(xyz), header=header)
                records.x,records.y,records.z = xyz.T
                records.point_source_id[:] = source_id(name)
                records.return_number[:] = 1
                records.number_of_returns[:] = 1
                writer.write_points(records)
                # Keep station-relative metres for ray triangulation. No sampling in KU2.laz.
                preview.append((xyz[(-n)%24::24]-st.origin).astype("<f4"))
                n += len(xyz)
            if n != st.count:
                raise ValueError(name)
            np.save(samples/(name+".npy"), np.concatenate(preview), allow_pickle=False)
            manifest["stations"][name] = dict(origin=st.origin, points=n, declared=st.declared)
            count += n
            print(f"{i}/{len(stations)} {name} {count:,} {perf_counter()-start:.1f}s",flush=True)
    with laspy.open(tmp) as src:
        if src.header.point_count != count:
            raise ValueError("Неполный LAZ")
        manifest.update(records=count, minimum=src.header.mins.tolist(), maximum=src.header.maxs.tolist(),
                        seconds=round(perf_counter()-start,2))
    tmp.replace(target)
    meta = dest/"source.tmp"
    meta.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    meta.replace(dest/"source.json")


if __name__ == "__main__":
    consolidate()
