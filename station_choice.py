"""Select supplemental RCP observations independently for each steel gap."""
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from steel_gaps import context_points, counts, supported

RADIUS = 14.
PER_GAP = 3
MAX_STATIONS = 12
MIN_GAIN = .05


def shortlist(stations, excluded, origin, gaps):
    """Bound IO across the scene, giving each gap its nearest candidate first."""
    eligible = [s for name,s in stations.items() if name not in excluded and s.count>0]
    requests = []
    for i,g in enumerate(gaps):
        if g["count"]<3 or g["offset"]>.025:
            continue
        center = np.add(origin,g["center"])
        ranked = sorted((float(np.linalg.norm(center-s.origin)),s.name) for s in eligible)
        for k,(distance,name) in enumerate(ranked[:PER_GAP]):
            if distance<=RADIUS:
                requests.append((k,distance,name,i))
    plan = defaultdict(list)
    for _,distance,name,i in sorted(requests):
        if name in plan or len(plan)<MAX_STATIONS:
            plan[name].append((i,distance))
    return dict(plan)


def spans(gap, points):
    segments = []
    for item in supported(gap,points):
        mid = (item["center"]-gap["center"]) @ gap["basis"][:,2]
        segments.append((float(mid-item["length"]/2),float(mid+item["length"]/2)))
    return segments


def total(spans):
    return sum(end-start for start,end in spans)


def evaluate(gap, base, before, extra, name, distance):
    hits = counts(gap,extra)
    after = spans(gap,np.vstack((base,extra))) if len(extra) else before
    # Reject a gain elsewhere that would discard a previously measured reach.
    retained = all(any(lo<=a+.01 and hi>=b-.01 for lo,hi in after) for a,b in before)
    gain = total(after)-total(before)
    reason = ("empty" if not len(extra) else "loss" if not retained else
              "no_gain" if gain<MIN_GAIN else "eligible")
    return dict(station=name,distance=round(distance,3),points=len(extra),
                joint=int((hits>=3).all(axis=0).sum()),length=round(total(after),4),
                gain=round(gain,4),reason=reason)


def rank(row):
    return (-row["gain"],-row["joint"],row["distance"],row["station"])


def select(stations, excluded, origin, gaps, primary):
    plan = shortlist(stations,excluded,origin,gaps)
    tree = cKDTree(primary) if plan else None
    local,baseline,rows,choices = {},{},defaultdict(list),{}
    for name,requests in plan.items():
        # Decode a station once, then score each assigned box in isolation.
        xyz = context_points(stations[name],origin,[gaps[i] for i,_ in requests])
        for i,distance in requests:
            g = gaps[i]
            if i not in local:
                ids = tree.query_ball_point(g["center"],np.linalg.norm(g["size"]/2+.04))
                local[i] = primary[ids]
                baseline[i] = spans(g,local[i])
            mask = (abs((xyz-g["center"]) @ g["basis"])<g["size"]/2+[.03,.03,0]).all(1)
            extra = xyz[mask]
            row = evaluate(g,local[i],baseline[i],extra,name,distance)
            rows[i].append(row)
            if row["reason"]=="eligible" and (i not in choices or rank(row)<rank(choices[i][0])):
                choices[i] = row,extra
    picks = {}
    for i,g in enumerate(gaps):
        g["stationTrials"] = sorted(rows[i],key=rank)
        if i in choices:
            row,extra = choices[i]
            row["reason"] = "selected"
            picks[i] = row["station"],extra
    selected = sorted({name for name,_ in picks.values()})
    # Intersecting boxes can contain the same observations. Append them once.
    extra = np.unique(np.vstack([v for _,v in picks.values()]),axis=0) if picks else np.empty((0,3))
    summary = dict(mode="auto",placement="RCP",selected=selected,screened=sorted(plan),
                   radius=RADIUS,perGap=PER_GAP,stationLimit=MAX_STATIONS,minGain=MIN_GAIN,
                   points=len(extra),records=sum(int(stations[n].count) for n in selected))
    return picks,extra,summary
