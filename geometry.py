"""Generate measurable candidates in a local, gravity-aligned frame (metres)."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def frame(points):
    # Local surface normals, then dominant horizontal direction modulo 90 degrees.
    tree = cKDTree(points)
    normals = []
    for batch in np.array_split(points, 12):
        near = points[tree.query(batch, k=14)[1]]
        d = near - near.mean(axis=1, keepdims=True)
        values, axes = np.linalg.eigh(d.transpose(0, 2, 1) @ d)
        normal = axes[:, :, 0]
        normal[values[:, 0] >= .14 * values[:, 1]] = 0
        normals.append(normal)
    normals = np.concatenate(normals)
    vertical = normals[(abs(normals[:, 2]) < .1) & (np.linalg.norm(normals, axis=1) > .9)]
    angles = np.rad2deg(np.arctan2(vertical[:, 1], vertical[:, 0])) % 90
    bins = np.histogram(angles, 180, (0, 90))[0]
    peak = ndimage.gaussian_filter1d(bins.astype(float), 1.5, mode="wrap").argmax() * .5 + .25
    offsets = (angles - peak + 45) % 90 - 45
    close = offsets[abs(offsets) < 2]
    yaw = peak + np.median(close) if len(close) >= 20 else 0.
    rot = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    return points @ rot, normals @ rot, rot


def surfaces(points, normals, axis, rot, capture=False):
    aligned = points[abs(normals[:, axis]) > .982]
    if len(aligned) < 100:
        return
    levels = aligned[:, axis]
    bins, counts = np.unique(np.rint(levels / .04), return_counts=True)
    order = np.argsort(counts)[::-1]
    used = []
    for idx in order[:32]:
        level = bins[idx] * .04
        if counts[idx] < 100 or any(abs(v - level) < .06 for v in used):
            continue
        level = np.median(levels[abs(levels - level) < .025])
        used.append(level)
        patch = aligned[abs(levels - level) < .024]
        uv = np.delete(patch, axis, 1)
        low = uv.min(0)
        cells = ((uv - low) / .22).astype(int)
        grid = np.zeros(cells.max(0) + 3, bool)
        grid[tuple((cells + 1).T)] = True
        labels, _ = ndimage.label(ndimage.binary_closing(grid))
        ids = labels[tuple((cells + 1).T)]
        for label in np.flatnonzero(np.bincount(ids) >= 100):
            if label == 0:
                continue
            mask = ids == label
            a, b = np.percentile(uv[mask], [1, 99], axis=0)
            span = b - a
            area = float(span.prod())
            if min(span) < .32 or area < .45 or (labels == label).sum() * .22**2 < .42 * area:
                continue
            center = np.insert((a + b) / 2, axis, level)
            # Zero thickness: back face not observed.
            yield dict(type="slab" if axis == 2 else "wall", center=rot @ center,
                       size=np.insert(span, axis, 0.), area=area, support=int(mask.sum()),
                       residual=np.median(abs(patch[mask, axis] - level)),
                       **({"_patch": patch[mask]} if capture else {}))


def circle_votes(uv, normal, rng, budget):
    # Pair normals in cross section. True cylinder normals intersect near the axis.
    tree = cKDTree(uv)
    i = rng.integers(len(uv), size=min(budget, len(uv) * 3))
    # Prefer local pairs to cover small pipes in dense scenes.
    ranks = rng.choice([35, 90, 180, 400], len(i))
    j = np.empty_like(i)
    for rank in np.unique(ranks):
        take = ranks == rank
        j[take] = tree.query(uv[i[take]], k=[int(rank)])[1][:, 0]
    ok = j < len(uv)
    i, j = i[ok], j[ok]
    a, b = normal[i], normal[j]
    delta = uv[j] - uv[i]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    valid = abs(cross) > .42
    t = (delta[:, 0] * b[:, 1] - delta[:, 1] * b[:, 0]) / np.where(valid, cross, 1)
    center = uv[i] + t[:, None] * a
    radii = abs(t)
    valid &= (radii > .025) & (radii < .52)
    valid &= abs(np.linalg.norm(center - uv[j], axis=1) - radii) < .018
    votes = np.column_stack((center[valid], radii[valid]))
    if not len(votes):
        return
    _, inverse, counts = np.unique(np.round(votes / .025), axis=0, return_inverse=True, return_counts=True)
    for k in np.argsort(counts)[::-1][:70]:
        if counts[k] < 5:
            break
        c = np.median(votes[inverse.reshape(-1) == k], axis=0)
        yield c[:2], c[2], tree.query_ball_point(c[:2], c[2] + .04)


def dense_votes(uv, normal, axis):
    # Projecting a long pipe onto its section can put thousands of neighbours
    # on the very same arc. Sample occupied cells so pairs span the circle.
    cells = np.floor(uv/.008).astype(int)
    _, ids = np.unique(cells, axis=0, return_index=True)
    if len(uv) < 1500 or len(ids) > .85*len(uv):
        return
    tree = cKDTree(uv)
    for center, radius, _ in circle_votes(uv[ids], normal[ids], np.random.default_rng(921+axis), 22000):
        nearby = tree.query_ball_point(center, radius+.04)
        if len(nearby) >= 500:
            yield center, radius, nearby


def pipes(points, normals, axis, rot, rng, budget=60000, dense=False):
    good = (abs(normals[:, axis]) < .16) & (np.linalg.norm(normals, axis=1) > .9)
    cloud = points[good]
    if len(cloud) < 80:
        return
    uv = np.delete(cloud, axis, 1)
    normal = np.delete(normals[good], axis, 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    found = []
    votes = dense_votes(uv, normal, axis) if dense else circle_votes(uv, normal, rng, budget)
    for center, radius, nearby in votes:
        if any(np.linalg.norm(center - c) < .035 and abs(radius - r) < .04 for c, r in found):
            continue
        ids = np.asarray(nearby, dtype=int)
        for tol in (.022, .012, .009):
            offsets = uv[ids] - center
            distance = np.linalg.norm(offsets, axis=1)
            aligned = abs((offsets * normal[ids]).sum(1)) > .94 * distance
            keep = ids[aligned & (abs(distance - radius) < min(tol, .22 * radius))]
            if len(keep) < 55:
                break
            xy = uv[keep]
            fit = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy**2).sum(1), rcond=None)[0]
            center = fit[:2]
            radius = np.sqrt(max(0, fit[2] + center @ center))
        if len(keep) < 55 or not .025 <= radius <= .5:
            continue
        if any(np.linalg.norm(center - c) < .035 and abs(radius - r) < .04 for c, r in found):
            continue
        found.append((center, radius))
        ordered = keep[np.argsort(cloud[keep, axis])]
        for part in np.split(ordered, np.flatnonzero(np.diff(cloud[ordered, axis]) > .19) + 1):
            if len(part) < (500 if dense else 55):
                continue
            axial = cloud[part, axis]
            lo, hi = np.percentile(axial, [1, 99])
            if hi - lo < max(.45, radius * 2.8):
                continue
            delta = uv[part] - center
            angle = np.arctan2(delta[:, 1], delta[:, 0])
            coverage = np.histogram2d(axial, angle, bins=(6, 18), range=((lo, hi), (-np.pi, np.pi)))[0]
            if ((coverage > 0).sum(1) >= 4).sum() < 4:
                continue
            if dense and (coverage.sum(0) >= 5).sum() < 10:
                continue
            residual = np.median(abs(np.linalg.norm(delta, axis=1) - radius))
            if residual > min(.006, radius * .08):
                continue
            yield dict(type="pipe", center=rot @ np.insert(center, axis, (lo + hi) / 2),
                       axis=rot[:, axis], length=hi - lo, radius=radius,
                       support=len(part), residual=residual, section=uv[part],
                       basis=np.delete(rot, axis, 1))


def reconstruct(points, model=None):
    if len(points) < 100:
        return [], np.eye(3)
    xyz, normals, rot = frame(points)
    rng = np.random.default_rng(42)
    objects = []
    for axis in range(3):
        objects.extend(surfaces(xyz, normals, axis, rot))
        objects.extend(pipes(xyz, normals, axis, rot, rng))
    objects.sort(key=lambda item: -item["support"])
    for i, obj in enumerate(objects, 1):
        obj["id"] = i
        obj["method"] = "geometry"
        if obj["type"] == "pipe":
            section = obj.pop("section")
            basis = obj.pop("basis")
            if model is not None:
                from generator import refine
                refine(model, obj, section, basis)
    return objects, rot
