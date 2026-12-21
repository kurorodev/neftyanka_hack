"""Cross-check a fitted S450 surface using S449 in the project frame. No refit."""
import json
from pathlib import Path

import numpy as np

from recap import catalog, read_cloud


def check(scene, station):
    if scene["run"]["source"] != "S450" or scene["run"].get("registration"):
        raise ValueError("Expected the single-station S450 demo")
    points, _ = read_cloud(station, limit=250000)
    rows = []
    for o in scene["objects"]:
        if o["type"] != "shell":
            continue
        centre = np.add(scene["origin"],o["center"])
        local = points+(station.origin-centre)
        u = local @ o["startDir"]
        v = local @ np.cross(o["axis"],o["startDir"])
        z = local @ o["axis"]
        theta = np.arctan2(v,u) % (2*np.pi)
        radial = np.hypot(u,v)-o["radius"]
        width, half = o["sweep"], o["length"]/2
        # Apply the observed footprint before any radial cut.
        footprint = (abs(z) <= half) & (theta <= width)
        mask = footprint & (abs(radial) <= .05)
        counts = np.histogram2d(z[mask],theta[mask],bins=(10,24),range=((-half,half),(0,width)))[0]
        values = abs(radial[mask])*1000
        rows.append(dict(objectId=o["id"], gateMm=50, inAngularHeightRange=int(footprint.sum()),
                         withinGate=len(values), within15mm=int((values<=15).sum()),
                         cellsAtLeastTwo=int((counts>=2).sum()), cells=240, grid=counts.astype(int).tolist(),
                         medianMm=float(np.median(values)) if len(values) else None,
                         p90Mm=float(np.percentile(values,90)) if len(values) else None))
    return dict(fittedOn="S450", checkedOn=station.name, frame="RCP", sampled=len(points), results=rows)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    data = json.loads((root/"Track1-S450.json").read_text(encoding="utf-8"))
    report = check(data,catalog(root)[0]["S449"])
    if not report["results"]:
        raise SystemExit("No surface detected on S450")
    (root/"shell-report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for row in report["results"]:
        print({k:v for k,v in row.items() if k != "grid"})
