"""Separate a supplemental RCP station from the remaining cross-check scans."""
import json
from pathlib import Path
import numpy as np

from assembly import block_stations
from benchmark_steel import check, embed
from recap import catalog, read_cloud


def audit(scene, stations):
    run = scene["run"]
    primary = {row["name"] for row in run.get("registration",[])} or {run["source"]}
    context = run["steelRefinement"]["context"]
    selected = context.get("selected") if context.get("mode")=="auto" else [context["station"]]
    screened = set(context.get("screened",selected))
    if primary & screened or not set(selected).issubset(screened):
        raise ValueError("Invalid station split")
    unused = [s for s in block_stations(stations) if s.name not in primary | screened]
    parts = [o for o in scene["objects"] if o.get("method")=="steel-gap"]
    results = []
    for st in unused:
        cloud,_ = read_cloud(st,limit=580000)
        cloud += np.subtract(st.origin,scene["origin"])
        checks = {}
        for obj in parts:
            delta = cloud-obj["center"]
            near = (np.abs(delta)<np.abs(obj["basis"]) @ (np.array(obj["size"])/2+.02)).all(axis=1)
            checks[str(obj["id"])] = check(obj,cloud[near]).tolist()
        results.append(dict(station=st.name,hits=checks))
    totals = {}
    for part in parts:
        key = str(part["id"])
        hist = np.sum([row["hits"][key] for row in results],axis=0) if results else np.zeros((3,8),int)
        totals[key] = dict(pointsPerFace=hist.sum(1).tolist(),jointSlices=int((hist>=3).all(0).sum()))
    selection = [dict(ids=g["ids"],station=g.get("contextStation"),trials=g.get("stationTrials",[]))
                 for g in scene["frameGaps"]]
    return dict(primary=sorted(primary),additional=selected,screened=sorted(screened),selection=selection,
                comparison=results,summary=totals,
                toleranceMm=14,slices=8,minimumPerFace=3,faces=["web","flange1","flange2"])


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed",action="store_true",help="Сохранить сверку дополнительных фрагментов в сцене")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    data = json.loads((root/"Track1-Frame.json").read_text())
    report = audit(data,catalog(root)[0])
    if args.embed:
        members = []
        for key,row in report["summary"].items():
            hist = np.zeros((3,8),int)
            for record in report["comparison"]:
                hist += np.array(record["hits"][key])
            members.append(dict(id=int(key),jointSlices=row["jointSlices"],
                                slicesPerFace=(hist>=3).sum(1).tolist()))
        embed(root,data,dict(stations=[r["station"] for r in report["comparison"]],members=members),
              stem="Track1-Frame")
    print(report["summary"])
    (root/"frame-gap-report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
