"""Cross-check measured I-section reaches on other RCS stations, without refitting."""
import json
from pathlib import Path
import numpy as np

from assembly import block_stations
from recap import catalog, read_cloud


def check(obj, xyz):
    width,depth,length = np.array(obj["size"])
    x,y,z = ((xyz-obj["center"]) @ obj["basis"]).T
    # Keep a margin at corners, where two different faces can score the same point.
    wing = (abs(x)>.025) & (abs(x)<=width/2)
    offsets = [(abs(y)<depth/2-.02,x),(wing,y+depth/2),(wing,y-depth/2)]
    result = []
    for inside,delta in offsets:
        keep = inside & (abs(delta)<=.014) & (abs(z)<=length/2)
        result.append(np.histogram(z[keep],8,range=(-length/2,length/2))[0])
    return np.array(result)


def audit(scene,stations):
    used = {row["name"] for row in scene["run"]["registration"]}
    members = [o for o in scene["objects"] if o.get("method")=="repeated-flange"]
    stations = [st for st in block_stations(stations) if st.name not in used]
    counts = np.zeros((len(members),3,8),dtype=int)
    for st in stations:
        p,_ = read_cloud(st,limit=580000)
        p += np.subtract(st.origin,scene["origin"])
        for j,o in enumerate(members):
            delta = p-o["center"]
            extent = np.abs(o["basis"]) @ (np.array(o["size"])/2+.02)
            mask = (abs(delta[:,0])<extent[0]) & (abs(delta[:,1])<extent[1]) & (abs(delta[:,2])<extent[2])
            counts[j] += check(o,p[mask])
    results = []
    for o,hist in zip(members,counts):
        results.append(dict(id=o["id"],kind=o["type"],group=o.get("columnGroup"),
                            length=round(o["length"],3),slicesPerFace=(hist>=3).sum(1).tolist(),
                            jointSlices=int((hist>=3).all(0).sum()),points=hist.tolist()))
    return dict(stations=[st.name for st in stations],limitPerStation=580000,toleranceMm=14,
                minimumPoints=3,faces=["web","lower flange","upper flange"],members=results)


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    data = json.loads((root/"Track1-Registered.json").read_text())
    report = audit(data,catalog(root)[0])
    print(report["stations"])
    for row in report["members"]:
        print(row["id"],row["slicesPerFace"],row["jointSlices"])
    (root/"steel-report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
