"""Blockwise reconstruction of the registered survey. Distances are in metres."""
from pathlib import Path
import json
import sys
import tempfile
import time

import numpy as np

from plant_cloud import DEST
from site_tiles import survey, detect, assemble, export, groups, address


def sample_blocks(source, folder, origin, basis, width, limit):
    """Balance XY density without discarding entire sparse stations or peripheral tiles."""
    chunks = {}
    counts = {}
    for name, info in source["stations"].items():
        local = np.load(folder/(name+".npy"), allow_pickle=False)
        if len(local) != (info["points"]+23)//24:
            raise ValueError(f"Недостаточно данных станции {name}")
        points = local + (np.array(info["origin"])-origin)
        for key, idx in groups(address(points, basis, width)).items():
            counts[key] = counts.get(key,0)+len(idx)
            chunks.setdefault(key,[]).append(points[idx].astype("f4"))
    result = np.empty((sum(min(limit,n) for n in counts.values()),3))
    offset = 0
    for key in sorted(counts):
        xyz = np.concatenate(chunks.pop(key))
        n = min(len(xyz),limit)
        result[offset:offset+n] = xyz[np.arange(n)*len(xyz)//n]
        offset += n
    return result



def recover_samples(dest, source, folder, progress=print):
    """Read the entire consolidated LAZ in station order. Check actual point IDs."""
    import laspy
    from plant_cloud import source_id
    with laspy.open(dest/"KU2.laz") as src:
        if src.header.point_count!=source["records"]:
            raise ValueError("Проверьте число точек KU2.laz")
        for i,(name,meta) in enumerate(source["stations"].items(),1):
            if i==1 or i%5==0:
                progress(f"Чтение KU2.laz · станция {i} из {len(source['stations'])}")
            count = 0
            pieces = []
            while count<meta["points"]:
                block = src.read_points(min(500000,meta["points"]-count))
                if not len(block) or not np.all(block.point_source_id==source_id(name)):
                    raise ValueError("Проверьте порядок и номера станций KU2.laz")
                part = block[(-count)%24::24]
                xyz = np.column_stack([part.x,part.y,part.z])
                pieces.append((xyz-meta["origin"]).astype("<f4"))
                count += len(block)
            np.save(folder/(name+".npy"),np.concatenate(pieces),allow_pickle=False)
        if src.points_read!=source["records"]:
            raise ValueError("Проверьте состав станций KU2.laz")

def build(dest=DEST, width=14., margin=1.5, per_block=110000, *, progress=print, reread=False):
    start = time.perf_counter()
    source = json.loads((dest/"source.json").read_text())
    progress('Подготовка станций КУ-2…')
    _, origin, basis, seeds, meta = survey()
    if meta["stations"] != list(source["stations"]) or meta["records"] != source["records"]:
        raise ValueError("Состав станций изменился. Повторите сборку облака.")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp) if reread else dest/"samples"
        if reread:
            recover_samples(dest,source,folder,progress)
        progress("Распределение облака по блокам…")
        points = sample_blocks(source,folder,origin,basis,width,per_block)
    meta.update(limitPerCore=per_block,projectStations=source["total"])
    print("Working points", len(points), "station proposals",len(seeds),flush=True)
    candidates = detect(points,origin,basis,seeds,meta,width,margin,progress=progress)
    progress(f"Объединяем {len(candidates)} кандидатов и проверяем по станциям…")
    objects = assemble(candidates,points,basis,meta,origin=origin)
    from plant_relief import complete
    complete(objects,points,basis,meta,progress)
    meta["processingSeconds"] = round(time.perf_counter()-start,2)
    progress(f"Сохраняем и проверяем IFC · {len(objects)} элементов…")
    export(dest/"Plant",points,origin,basis,objects,meta,Path(sys.executable))
    print("Ready",round(time.perf_counter()-start,2),flush=True)


if __name__=="__main__":
    build()
