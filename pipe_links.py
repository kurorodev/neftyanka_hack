"""Short links between free pipe ends, only when supported by the cloud."""
from collections import Counter
from itertools import combinations

import numpy as np


def probe(a, b, points, tree):
    u, v = np.array(a["axis"]), np.array(b["axis"])
    radius = (a["radius"]+b["radius"])/2
    if abs(u@v) < .9998 or abs(a["radius"]-b["radius"]) > .06*radius:
        return
    delta = np.subtract(b["center"], a["center"])
    ea, eb = int(np.sign(delta@u)), int(-np.sign(delta@v))
    start = a["center"]+ea*u*a["length"]/2
    end = b["center"]+eb*v*b["length"]/2
    length = float(np.linalg.norm(end-start))
    if not .09 <= length <= min(.6, 4*radius):
        return
    axis = (end-start)/length
    if (ea*u)@axis < .9995 or (-eb*v)@axis < .9995:
        return
    offset = max(np.linalg.norm(np.cross(end-start, d)) for d in (u,v))
    if offset > min(.012, .12*radius):
        return
    center = (start+end)/2
    near = points[tree.query_ball_point(center, np.hypot(length/2,radius+.013))]-start
    t = near @ axis
    radial = near-t[:,None]*axis
    errors = abs(np.linalg.norm(radial, axis=1)-radius)
    keep = (t > .002) & (t < length-.002) & (errors <= min(.012, .12*radius))
    # Reject isolated rings, one-sided strips and blind stretches.
    x = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    x /= np.linalg.norm(x)
    theta = np.arctan2(radial[keep]@x, radial[keep]@np.cross(axis,x))
    bins = max(3, int(np.ceil(length/.14)))
    hist = np.histogram2d(t[keep], theta, bins=(bins,16), range=((0,length),(-np.pi,np.pi)))[0]
    gap = np.diff(np.r_[0.,np.sort(t[keep]),length]).max()
    # Wider concentric surfaces can indicate a flange or equipment.
    wide = (t > .002) & (t < length-.002) & (errors > .02) & (errors < .065)
    peak = np.histogram(t[wide], bins=max(3, int(np.ceil(length/.04))), range=(0.,length))[0].max()
    supported = (gap <= min(.055,length/4) and hist.sum(1).min() >= 12 and
                 (hist > 0).sum(1).min() >= 5 and peak < 12 and np.median(errors[keep]) <= .005)
    return dict(type="pipe", method="scan-link", center=center, axis=axis, radius=radius,
                length=length, pipeIds=[a["id"],b["id"]], ends=[ea,eb], axisOffset=float(offset),
                support=int(keep.sum()), residual=float(np.median(errors[keep])) if keep.any() else None,
                eligible=bool(supported), widePeak=int(peak),
                maxSpacing=float(gap), sectors=(hist>0).sum(1).tolist())


def link_pipes(objects, points, tree, *, defer=False):
    pipes = [o for o in objects if o["type"]=="pipe" and o.get("method")!="scan-link"]
    occupied = {(key,end) for o in objects if "pipeIds" in o for key,end in zip(o["pipeIds"],o["ends"])}
    options, used = [], Counter()
    for a,b in combinations(pipes,2):
        hit = probe(a,b,points,tree)
        if not hit:
            continue
        ends = list(zip(hit["pipeIds"],hit["ends"]))
        if occupied.intersection(ends):
            continue
        # Do not place a connector over an already reconstructed segment.
        for other in pipes:
            if other["id"] in hit["pipeIds"] or abs(hit["axis"] @ other["axis"]) < .99:
                continue
            d = hit["center"]-other["center"]
            along = d @ hit["axis"]
            if abs(along) < (hit["length"]+other["length"])/2 and np.linalg.norm(
                    d-along*hit["axis"]) < hit["radius"]+other["radius"]:
                break
        else:
            options.append((a,hit,ends))
            used.update(ends)
    next_id = max((o["id"] for o in objects),default=0)+1
    for a, hit, ends in options:
        eligible = hit.pop("eligible")
        if not defer and eligible and all(used[end]==1 for end in ends):
            objects.append(dict(hit,id=next_id))
            next_id += 1
        else:
            review = {k: hit[k] for k in ("pipeIds","ends","center","axis","length","radius",
                                          "support","residual","maxSpacing","sectors","widePeak")}
            review["ambiguous"] = any(used[e] > 1 for e in ends)
            a.setdefault("gapReviews", []).append(review)
