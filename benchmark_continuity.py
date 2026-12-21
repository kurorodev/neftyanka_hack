"""Audit one unresolved pair using registered stations excluded from reconstruction."""
import json
from pathlib import Path
import numpy as np
from recap import catalog, read_cloud
from assembly import block_stations

ROOT = Path(__file__).resolve().parent


def audit(scene, stations):
    gap = next(g for obj in scene["objects"] for g in obj.get("gapReviews", [])
               if set(g["pipeIds"]) == {9, 35})
    used = {s["name"] for s in scene["run"]["registration"]}
    center = np.add(scene["origin"],gap["center"])
    rows = []
    for station in block_stations(stations):
        if station.name in used:
            continue
        p, _ = read_cloud(station, limit=580000)
        p += station.origin-center
        along = p @ gap["axis"]
        dr = np.linalg.norm(p-along[:,None]*gap["axis"],axis=1)-gap["radius"]
        bound = gap["length"]/2
        keep = (abs(along) < bound) & (abs(dr) < .06)
        hist = np.histogram2d(along[keep], dr[keep], bins=(10,12),
                              range=((-bound,bound),(-.06,.06)))[0]
        rows.append(dict(station=station.name, within12mm=int((abs(dr[keep]) < .012).sum()),
                         within60mm=int(keep.sum()), histogram=hist.astype(int).tolist()))
    return dict(gap=gap, unusedStations=rows, frame="RCP",
                bins="10 equal axial strips by 12 signed radial bins from -60 to +60 mm")


if __name__ == "__main__":
    scene = json.loads((ROOT/"Track1-Registered.json").read_text())
    report = audit(scene, catalog(ROOT)[0])
    (ROOT/"continuity-report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for row in report["unusedStations"]:
        if row["within60mm"]:
            print(row["station"],row["within12mm"],row["within60mm"],np.sum(row["histogram"],axis=1))
