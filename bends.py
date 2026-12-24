"""Fit 90-degree elbows only where the scan supports an actual curved surface."""
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree


def corner_geometry(a, b):
    u, v = np.array(a["axis"]), np.array(b["axis"])
    r = (a["radius"] + b["radius"]) / 2
    if abs(u @ v) > .005 or abs(a["radius"] - b["radius"]) > .06*r:
        return
    delta = np.subtract(b["center"], a["center"])
    x, y = np.linalg.lstsq(np.c_[u, -v], delta, rcond=None)[0]
    offset = np.linalg.norm(u*x - v*y - delta)
    gaps = abs(np.array([x, y])) - .5*np.array([a["length"], b["length"]])
    if offset > min(.016, .15*r) or gaps.min() < -1.6*r or gaps.max() > 5*r:
        return
    ends = np.sign([x, y]).astype(int)
    if 0 in ends:
        return
    corner = (a["center"] + u*x + b["center"] + v*y) / 2
    u, v = -ends[0]*u, -ends[1]*v
    v = v - (u @ v)*u
    v /= np.linalg.norm(v)
    # A fitting may shorten either straight segment, but never span an
    # unobserved straight gap or consume an entire segment.
    low = max(1.25*r, gaps.max())
    high = min(5*r, a["length"] + gaps[0] - .2, b["length"] + gaps[1] - .2)
    if high <= low:
        return
    return corner, u, v, ends, r, gaps, low, high, offset


def candidate(a, b, points, tree):
    geom = corner_geometry(a, b)
    if geom is None:
        return
    corner, u, v, ends, r, gaps, low, high, offset = geom
    nearby = points[tree.query_ball_point(corner, high+r+.03)] - corner
    X, Y, Z = (nearby @ np.column_stack((u, v, np.cross(u, v)))).T
    tol = min(.012, .105*r)
    # Neither straight cylinder alone may explain the mid-bend evidence.
    unique = (abs(np.hypot(X, Z)-r) > 1.8*tol) & (abs(np.hypot(Y, Z)-r) > 1.8*tol)
    region = (abs(Z) < r+tol) & (X > -r-tol) & (Y > -r-tol)
    X, Y, Z, unique = (arr[region] for arr in (X, Y, Z, unique))
    if unique.sum() < 30:
        return

    def assess(R):
        # Centreline runs from corner + R*u to corner + R*v.
        angle = np.arctan2(R-X, R-Y)
        d = np.hypot(R-X, R-Y) - R
        error = abs(np.hypot(d, Z) - r)
        good = (angle >= 0) & (angle < np.pi/2) & (error < tol)
        if good.sum() < 64:
            return
        circum = np.arctan2(Z[good], d[good])
        hist = np.histogram2d(angle[good], circum, bins=(8, 16),
                              range=((0, np.pi/2), (-np.pi, np.pi)))[0]
        sectors = (hist > 0).sum(axis=1)
        mid = good & unique & (angle > .32) & (angle < np.pi/2-.32)
        if mid.sum() < 30 or sectors.min() < 3 or hist.sum(1).min() < 5:
            return
        central = np.histogram(angle[mid], bins=4, range=(.32, np.pi/2-.32))[0]
        if central.min() < 3:
            return
        residual = float(np.median(error[mid]))
        score = np.minimum(hist, 3).sum() * (1 - .7*residual/tol)
        return float(score), R, int(good.sum()), int(mid.sum()), residual, sectors.tolist()

    def search(grid):
        return max((result for R in grid if (result := assess(R))), default=None)
    step = tol*.6
    best = search(np.arange(low, high, step))
    if best is None:
        return
    best = search(np.linspace(max(low, best[1]-step), min(high, best[1]+step), 13)) or best
    score, R, support, mid_count, residual, sectors = best
    if residual > .62*tol:
        return
    origin = corner + R*(u+v)
    obj = dict(type="bend", method="arc", radius=r, bendRadius=R, length=np.pi*R/2,
               center=origin - R*(u+v)/np.sqrt(2), bendOrigin=origin,
               startDir=-v, endDir=-u, pipeIds=[a["id"], b["id"]], ends=ends.tolist(),
               support=support, arcSupport=mid_count, residual=residual, sectors=sectors,
               axisOffset=offset)
    return score, obj, R-gaps


def trim_pipes(index, ports, trim):
    for (i, end), amount in zip(ports, trim):
        pipe = index[i]
        pipe.setdefault("original", dict(center=pipe["center"], length=pipe["length"]))
        pipe["center"] = np.asarray(pipe["center"]) - np.asarray(pipe["axis"])*end*amount/2
        pipe["length"] -= amount
        pipe.pop("scanCheck", None)


def connect(objects, points, *, defer_links=False, new_ids=None):
    """Update a fresh scene in place. Each pipe end belongs to at most one bend."""
    pipes = [o for o in objects if o["type"] == "pipe" and o.get("method")!="scan-link"]
    if len(pipes) < 2:
        return
    tree = cKDTree(points)
    options = []
    for a, b in combinations(pipes, 2):
        if new_ids is not None and a["id"] not in new_ids and b["id"] not in new_ids:
            continue
        hit = candidate(a, b, points, tree)
        if hit:
            options.append(hit)
    taken = {(key,end) for o in objects if "pipeIds" in o for key,end in zip(o["pipeIds"],o["ends"])}
    index = {o["id"]: o for o in pipes}
    next_id = max(o["id"] for o in objects) + 1
    for _, obj, trim in sorted(options, reverse=True, key=lambda x: x[0]):
        ports = list(zip(obj["pipeIds"], obj["ends"]))
        if taken.intersection(ports) or any(index[i]["length"] - t < .2 for (i, _), t in zip(ports, trim)):
            continue
        obj["id"] = next_id
        trim_pipes(index, ports, trim)
        taken.update(ports)
        objects.append(obj)
        next_id += 1
    from pipe_links import link_pipes
    if new_ids is not None:
        for pipe in pipes:
            pipe.pop("gapReviews",None)
    link_pipes(objects, points, tree, defer=defer_links)
