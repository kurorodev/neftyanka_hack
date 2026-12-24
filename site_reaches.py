"""Recheck interruptions in aligned I-sections across registered station blocks."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from profiles import overlaps_profile
from site_pipes import read_station
from steel_gaps import counts, intervals, supported
from site_steel import check_section,supported as passed
import numpy as np


def samples(stations,origin,parts,gaps):
    index = {o["id"]:o for o in parts}
    requests = defaultdict(list)
    for i,g in enumerate(gaps):
        mid = g["center"]+origin
        ranked = sorted((float(np.linalg.norm(mid-s.origin)),s.name) for s in stations.values())
        names = {name for d,name in ranked[:4] if d<=12.}
        for key in g["ids"]:
            names.update(index[key].get("stationsSeen",[]))
        for name in sorted(names):
            requests[name].append(i)
    def read(name):
        return read_station(stations[name],origin,[gaps[i] for i in requests[name]])
    scans = [dict() for g in gaps]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name,p in zip(requests,pool.map(read,requests)):
            for i in requests[name]:
                g = gaps[i]
                local = (p-g["center"])@g["basis"]
                keep = (abs(local)<g["size"]/2+[.03,.03,0]).all(1)
                if keep.any():
                    scans[i][name] = p[keep]
    return scans


def refine(parts,gaps,clouds):
    """Fit visible runs, withholding every fifth point before measuring each gap."""
    start = len(parts)
    rejected = 0
    for g,scans in zip(gaps,clouds,strict=True):
        p = np.vstack(list(scans.values())) if scans else np.empty((0,3))
        fit = np.arange(len(p))%5!=4
        train,test = p[fit],p[~fit]
        sources = np.repeat(list(scans),[len(v) for v in scans.values()])[~fit] if scans else []
        stride = max(1,(len(p)+1799)//1800)
        g.update(pieces=[],stations=list(scans),hits=counts(g,train).tolist(),
                 checkHits=counts(g,test).tolist(),fitCount=len(train),testCount=len(test),
                 pointsMM=np.rint((p[::stride]-g["center"])*1000).astype(int).tolist())
        if not len(test):
            continue
        for o in supported(g,train):
            audit = check_section(o,test)
            if not passed(audit) or overlaps_profile(o,parts):
                rejected += 1
                continue
            q = (test-o["center"])@o["basis"]
            near = q[(abs(q)<=o["size"]/2+[.03,.03,0]).all(1),:2]
            step = max(1,(len(near)+599)//600)
            which = [name for name,points in scans.items() if check_section(o,points)["points"]]
            witnesses = [name for name in which if check_section(o,test[sources==name])["points"]]
            audit.update(stations=witnesses,passed=True,plotMM=np.rint(near[::step]*1000).astype(int).tolist())
            o.update(id=len(parts)+1,blocks=[],stationsSeen=which,steelCheck=audit)
            if g.get("group"):
                o["columnGroup"] = g["group"]
            parts.append(o)
            g["pieces"].append(o["id"])
    return dict(checked=len(gaps),added=len(parts)-start,rejected=rejected,
                length=round(float(sum(o["length"] for o in parts[start:])),4))


def add_reaches(parts,stations,origin,meta):
    gaps = list(intervals(parts))
    meta["steelGaps"] = refine(parts,gaps,samples(stations,origin,parts,gaps))
    meta["frameGaps"] = gaps
