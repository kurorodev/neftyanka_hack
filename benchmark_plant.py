"""Cross-check completion on an alternate per-station stride of the same survey."""
import json

import numpy as np
from scipy.spatial import cKDTree

from plant_cloud import DEST, source_id
from semantics import assign


def alternate(folder,origin):
    import laspy
    source = json.loads((folder/"source.json").read_text())
    pieces = []
    with laspy.open(folder/"KU2.laz") as src:
        for i,(name,meta) in enumerate(source["stations"].items(),1):
            if i%20==0:
                print("LAZ",i,len(source["stations"]),flush=True)
            count = 0
            while count<meta["points"]:
                p = src.read_points(min(500000,meta["points"]-count))
                if not len(p) or not np.all(p.point_source_id==source_id(name)):
                    raise ValueError("Unexpected station order")
                # Reconstruction used 0,24,48,... in each scan. This stride is disjoint.
                rows = p[(12-count)%120::120]
                pieces.append(np.column_stack([rows.x,rows.y,rows.z])-origin)
                count += len(p)
        if src.points_read!=src.header.point_count:
            raise ValueError("Unexpected extra points")
    return np.concatenate(pieces)


def compare(model,points):
    basis = np.asarray(model["basis"])
    objects = model["objects"]
    tree = cKDTree(points)
    hits = np.zeros(len(points),bool)
    stats = dict(sample=len(points))
    for group in ("base","section-vote","survey-grid"):
        subset = [o for o in objects if (o["method"] if o["method"] in ("section-vote","survey-grid") else "base")==group]
        ids,_,err = assign(points,subset,basis,tree=tree)
        gained = (ids!=0)&~hits
        hits |= gained
        stats[group] = dict(gained=int(gained.sum()),total=int(hits.sum()),
                            medianMM=round(1000*float(np.median(err[gained])),2) if gained.any() else None)
    return stats


if __name__=="__main__":
    scene = json.loads((DEST/"Plant.json").read_text())
    print(compare(scene,alternate(DEST,scene["origin"])))
