"""Audit grid additions using held-out records from the same RCS scans."""
import json
from pathlib import Path
import numpy as np

from dense_planes import refine, Evidence
from planar import footprint_mask
from recap import catalog, station_blocks
from registration import station_rotation

ROOT = Path(__file__).resolve().parent


def audit(scene, stations):
    basis = np.asarray(scene["basis"])
    run = scene["run"]
    entries = run.get("registration",[dict(name=run["source"])])
    items = []
    for obj in scene["objects"]:
        fp = obj.get("footprint")
        if not fp:
            continue
        if "initialRects" in fp:
            fp["rects"] = fp.pop("initialRects")
            fp["occupied"] -= fp.pop("addedCells")
            obj["area"] -= fp.pop("addedArea")
            del fp["extraSupport"],fp["addedRects"]
        items.append(obj)
    holdout = []

    def records():
        # The first pass takes indices 0, stride, ... in each RCS before the radius cut.
        rng = np.random.default_rng(42)
        for entry in entries:
            st = stations[entry["name"]]
            stride = (st.count+199999)//200000
            start = 0
            rotation,offset = station_rotation(st),np.zeros(3)
            if "toProject" in entry:
                mat = np.array(entry["toProject"])
                rotation,offset = mat[:3,:3],mat[:3,3]-scene["origin"]
            for block in station_blocks(st):
                reserve = (rng.random(len(block))<.2) & (np.arange(start,start+len(block))%stride!=0)
                start += len(block)
                near = np.einsum("ij,ij->i",block,block)<=100.
                xyz = block[near] @ rotation.T+offset
                holdout.append(xyz[reserve[near]])
                yield xyz[~reserve[near]]

    stats = refine(items,records(),basis)
    selected = []
    for obj in items:
        fp = obj["footprint"]
        if fp.get("addedCells"):
            mask = footprint_mask(dict(shape=fp["shape"],occupied=fp["addedCells"],rects=fp["addedRects"]))
            evidence = Evidence(obj)
            evidence.mask = ~mask
            selected.append(evidence)
    for xyz in holdout:
        local = xyz @ basis
        for e in selected:
            e.observe(local)
    counts = np.concatenate([e.moments[0,~e.mask.ravel()] for e in selected]) if selected else np.empty(0)
    return dict(trainingRecords=stats["points"],heldOutRecords=sum(map(len,holdout)),
                newCells=len(counts), hitAtLeastOne=int((counts>=1).sum()),
                hitAtLeastThree=int((counts>=3).sum()))


if __name__ == "__main__":
    stations = catalog(ROOT)[0]
    results = {}
    for stem in ("Track1-S008","Track1-Registered","Track1-S450"):
        results[stem] = audit(json.loads((ROOT/(stem+".json")).read_text()),stations)
        print(stem,results[stem],flush=True)
    (ROOT/"plane-report.json").write_text(json.dumps(results,indent=2)+"\n")
