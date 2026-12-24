"""Visible arcs of cylindrical shells. No caps, wall thickness or process type inferred."""
import numpy as np


def seeds(xy, normals):
    # Intersections of separated, nearly radial normals vote in centre/radius space.
    i, j = np.random.default_rng(12).integers(len(xy), size=(2, 100000))
    a, b = normals[i], normals[j]
    cross = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    d = xy[j]-xy[i]
    ok = abs(cross) > .35
    r = (d[:, 0]*b[:, 1] - d[:, 1]*b[:, 0]) / np.where(ok, cross, 1)
    c = xy[i]+r[:, None]*a
    ok &= (abs(r) > .7) & (abs(r) < 6.3) & (abs(np.linalg.norm(c-xy[j], axis=1)-abs(r)) < .055)
    votes = np.column_stack([c[ok], abs(r[ok])])
    cells, counts = np.unique(np.round(votes/.15), axis=0, return_counts=True)
    for k in np.argsort(counts)[::-1][:12]:
        if counts[k] < 15:
            break
        yield cells[k]*.15


def fit_circle(xy, guess, tolerances):
    centre, radius = guess[:2], guess[2]
    for tolerance in tolerances:
        delta = xy-centre
        dist = np.linalg.norm(delta, axis=1)
        keep = (abs(dist-radius) < tolerance) & (dist > 0)
        if keep.sum() < 150:
            return
        jac = np.column_stack([delta[keep]/dist[keep, None], np.ones(keep.sum())])
        step, _, rank, _ = np.linalg.lstsq(jac, dist[keep]-radius, rcond=None)
        centre, radius = centre+step[:2], radius+step[2]
        if rank < 3 or abs(radius-guess[2]) > .3 or np.linalg.norm(centre-guess[:2]) > .35:
            return
    return np.r_[centre, radius]


def measure(points, normals, guess, basis):
    xy = points[:, :2]
    direction = xy-guess[:2]
    # Avoid fitting cylinders to corners or unrelated planes.
    aligned = abs(np.einsum("ij,ij->i", direction, normals)) > .966*np.linalg.norm(direction, axis=1)
    points, xy = points[aligned], xy[aligned]
    fit = fit_circle(xy, guess, [.14, .075, .04, .025, .02, .02])
    if fit is None or not .75 <= fit[2] <= 6:
        return
    centre, radius = fit[:2], fit[2]
    delta = xy-centre
    residual = abs(np.linalg.norm(delta, axis=1)-radius)
    valid = residual < .015
    if valid.sum() < 600:
        return
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    # Put the seam inside the biggest unobserved angular gap. Trim the edges.
    hist = np.histogram(angle[valid], bins=72, range=(-np.pi, np.pi))[0]
    bins = np.flatnonzero(hist >= 8)
    if len(bins) < 15:
        return
    gaps = np.diff(np.r_[bins, bins[0]+72])
    k = gaps.argmax()
    seam = (bins[k]+.5+gaps[k]/2)*np.pi/36-np.pi
    theta = (angle-seam) % (2*np.pi)
    lo, hi = np.percentile(theta[valid], [1, 99])
    z = points[:, 2]
    bottom, top = np.percentile(z[valid], [1, 99])
    sweep = hi-lo
    if sweep < np.deg2rad(70) or top-bottom < 1.2:
        return
    keep = valid & (theta >= lo) & (theta <= hi) & (z >= bottom) & (z <= top)
    if keep.sum() < 550 or np.median(residual[keep]) > .006:
        return
    # Require consistent 2-D coverage, not just a ring at one height and a vertical strip.
    grid = np.histogram2d(z[keep], theta[keep], bins=(10, 24), range=((bottom, top), (lo, hi)))[0]
    dense = grid >= 2
    if dense.mean() < .48 or (dense.sum(1) >= 8).sum() < 8 or (dense.sum(0) >= 3).sum() < 18:
        return
    middle = (bottom+top)/2
    # Do not span disjoint patches separated by a blank band.
    if not dense.any(axis=0).all() or not dense.any(axis=1).all():
        return
    # A gap may straddle a bin edge. Ignore one or two isolated points in the gap.
    for values, span, divisions in ((z[keep], top-bottom, 10), (theta[keep], sweep, 24)):
        ordered = np.sort(values)
        if np.max(ordered[3:]-ordered[:-3]) > span/divisions:
            return
    halves = [fit_circle(xy[keep & side], fit, [.015, .012]) for side in (z < middle, z >= middle)]
    if any(h is None for h in halves):
        return
    diff = halves[0]-halves[1]
    if abs(diff[2]) > .035 or np.linalg.norm(diff[:2]) > .045:
        return
    start = seam+lo
    return dict(type="shell", method="arc-fit", center=basis @ np.r_[centre, middle],
                axis=basis[:, 2], startDir=basis @ [np.cos(start), np.sin(start), 0.],
                sweep=float(sweep), radius=float(radius), length=float(top-bottom),
                support=int(keep.sum()), residual=float(np.median(residual[keep])),
                grid=grid.astype(int).tolist(), halfRadiusDelta=float(abs(diff[2])),
                halfCenterDelta=float(np.linalg.norm(diff[:2])),
                extent="observed arc and height only", functionConfirmed=False)


def shells(xyz, normals, basis):
    valid = (abs(normals[:, 2]) < .13) & (np.linalg.norm(normals, axis=1) > .8)
    points = xyz[valid]
    if len(points) < 600:
        return
    radial = normals[valid, :2].copy()
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    found = []
    for guess in seeds(points[:, :2], radial):
        if any(np.linalg.norm(guess-c) < .25 for c in found):
            continue
        item = measure(points, radial, guess, basis)
        if item is None:
            continue
        key = np.r_[(item["center"] @ basis)[:2], item["radius"]]
        if not any(np.linalg.norm(key-c) < .12 for c in found):
            found.append(key)
            yield item


def horizontal_shells(xyz, normals, basis):
    """Fit open patches in right-handed transverse sections of the building frame."""
    for order in ([1, 2, 0], [2, 0, 1]):
        for item in shells(xyz[:, order], normals[:, order], basis[:, order]):
            item.update(orientation="horizontal", extent="observed arc and axial length only")
            yield item
