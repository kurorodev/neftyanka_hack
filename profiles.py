"""Fit I-section candidates to measured faces in the S095 block (metres)."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def flange(x, y, bins, span):
    # y points away from the web centre towards this flange. Count occupied
    # longitudinal slices to reduce bias from dense, local scan patches.
    region = (abs(x) > .025) & (abs(x) < .14) & (y > .4 * span) & (y < span / 2 + .12)
    edges = np.arange(0., span / 2 + .13, .004)
    hist = np.histogram2d(y[region], bins[region], bins=(edges, np.arange(9)))[0]
    scores = gaussian_filter1d(np.minimum(hist, 4).sum(axis=1), 1.4)
    if scores.max() < 3:
        return
    peak = edges[scores.argmax()] + .002
    near_peak = y[region & (abs(y - peak) < .012)]
    if not len(near_peak):
        return
    level = np.median(near_peak)
    on = abs(y - level) < .012
    # Estimate the width from contiguous strips on either side of the web.
    widths = []
    for side in (-1, 1):
        strips = np.histogram2d(side * x[on], bins[on], bins=(np.arange(.02, .281, .02), np.arange(9)))[0]
        active = (strips > 0).sum(axis=1) >= 3
        n = next((i for i, good in enumerate(active) if not good), len(active))
        extent = .02 * (n + 1)
        if 0 < n < len(active):
            edge = side * x[on]
            extent = np.percentile(edge[(edge >= .02) & (edge <= extent)], 99)
        widths.append(extent)
    return level, widths


def fit_profile(local, span, length, *, partial_web=False):
    """Coordinates are across the flange, along the web and along the member."""
    x, y, z = local.T
    bins = np.clip(((z / length + .5) * 8).astype(int), 0, 7)
    lower = flange(x, -y, bins, span)
    upper = flange(x, y, bins, span)
    if not lower or not upper:
        return
    planes = np.array([-lower[0], upper[0]])
    depth = planes[1] - planes[0]
    widths = np.array([lower[1], upper[1]])
    if not .14 <= depth <= .55:
        return
    # At least one flange must have two bounded wings. A floor surface
    # touching the other flange can make its measured width unbounded.
    bounded = (widths.min(axis=1) >= .05) & (widths.max(axis=1) <= .24)
    if not bounded.any():
        return
    width = np.median(widths[bounded].sum(axis=1))
    if not .35 * depth <= width <= 1.35 * depth:
        return
    web = (abs(x) < .014) & (y > planes[0] + .02) & (y < planes[1] - .02)
    masks = [web]
    errors = [abs(x[web])]
    for plane in planes:
        on = (abs(y - plane) < .012) & (abs(x) <= width / 2) & (abs(x) > .025)
        masks.append(on)
        errors.append(abs(y[on] - plane))
    coverage = np.array([np.bincount(bins[m], minlength=8) >= 3 for m in masks])
    if coverage.sum(axis=1).min() < 5 or coverage.all(axis=0).sum() < 4:
        return
    if not partial_web and np.histogram(y[web], bins=5, range=tuple(planes))[0].min() < 4:
        return
    residuals = np.concatenate(errors)
    return planes.mean(), width, depth, len(residuals), np.median(residuals), coverage.sum(axis=1)


def profiles(faces, basis, xyz, tree, axis):
    """Reuse the pipe search tree built in the plane normal to the axis."""
    for face in faces:
        size = face["size"]
        if size.argmax() != axis:
            continue
        across = int(size.argmin())
        depth_axis = 3 - axis - across
        span, length = size[depth_axis], size[axis]
        if span < .14 or (axis != 2 and depth_axis != 2):
            continue
        center = face["center"] @ basis
        ids = tree.query_ball_point(np.delete(center, axis), .42)
        delta = xyz[ids] - center
        near = delta[abs(delta[:, axis]) <= length / 2]
        order = [across, depth_axis, axis]
        fit = fit_profile(near[:, order], span, length)
        if fit is None:
            continue
        offset, width, depth, support, residual, coverage = fit
        center[depth_axis] += offset
        rotation = basis[:, order].copy()
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        yield face, dict(type="column" if axis == 2 else "beam", method="geometry",
                         profile="I", webThickness=None, flangeThickness=None,
                         center=basis @ center, basis=rotation, axis=rotation[:, 2],
                         size=np.array([width, depth, length]), length=length, support=support,
                         residual=residual, slices=coverage)


def flange_pairs(faces, basis, axis):
    """Seed a web between parallel flanges, including where the web meets another member."""
    ordered = []
    for face in faces:
        size = face["size"]
        depth = int(size.argmin())
        if size.argmax() != axis or (axis != 2 and depth != 2):
            continue
        across = 3-axis-depth
        if not .1 <= size[across] <= .32:
            continue
        centre = face["center"] @ basis
        for other, mid, normal in ordered:
            if depth != normal or abs(mid[across]-centre[across]) > .016:
                continue
            width = size[across]
            span = abs(centre[depth]-mid[depth])
            if abs(other["size"][across]-width) > .02 or not .14 <= span <= .55:
                continue
            if not .35*span <= width <= 1.35*span:
                continue
            lo = max(mid[axis]-other["size"][axis]/2, centre[axis]-size[axis]/2)
            hi = min(mid[axis]+other["size"][axis]/2, centre[axis]+size[axis]/2)
            if hi-lo < max(1.25, .8*max(size[axis], other["size"][axis])):
                continue
            pos = (mid+centre)/2
            pos[axis] = (lo+hi)/2
            dims = np.zeros(3)
            dims[axis], dims[depth] = hi-lo, span
            yield face, other, dict(center=basis @ pos, size=dims)
        ordered.append((face, centre, depth))


def paired_profiles(faces, basis, xyz, tree, axis):
    for a, b, web in flange_pairs(faces, basis, axis):
        for _, obj in profiles([web], basis, xyz, tree, axis):
            size = web["size"]
            if (min(obj["slices"]) >= 7 and obj["residual"] <= .005 and
                    abs(obj["size"][1]-(size.sum()-size[axis])) < .02 and
                    abs(obj["size"][0]-np.partition(a["size"], 1)[1]) < .035):
                obj["method"] = "paired-flanges"
                yield a, b, obj


def overlaps_profile(item, existing):
    for other in existing:
        if other["type"] != item["type"] or abs(item["axis"] @ other["axis"]) < .999:
            continue
        d = (item["center"]-other["center"]) @ item["basis"]
        overlap = .5*(item["length"]+other["length"])-abs(d[2])
        if np.linalg.norm(d[:2]) < .045 and overlap > .5*min(item["length"], other["length"]):
            return True
    return False


def explained_by_steel(pipe, section, cross, steel):
    """Reject spurious circles whose support is a web/flange corner."""
    for member in steel:
        if abs(pipe["axis"] @ member["axis"]) < .999:
            continue
        offset = (pipe["center"]-member["center"]) @ member["basis"]
        w, h, length = member["size"]/2
        if abs(offset[2])+pipe["length"]/2 > length+.15:
            continue
        if np.linalg.norm(offset[:2]) > np.hypot(w,h)+pipe["radius"]:
            continue
        uv = section-pipe["center"] @ cross
        x, y = abs(uv @ (cross.T @ member["basis"][:, :2])+offset[:2]).T
        near = ((x < .006) & (y <= h+.006)) | ((x <= w+.006) & (abs(y-h) < .006))
        if near.mean() > .92:
            return True
    return False
