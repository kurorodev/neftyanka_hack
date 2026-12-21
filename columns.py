"""Trace vertical I-sections through the S095 scans without filling blind gaps."""
import numpy as np


def compatible(a, b):
    return (np.linalg.norm(a["center"][:2] - b["center"][:2]) <= .055
            and abs(a["basis"][:, 0] @ b["basis"][:, 0]) > .999
            and np.max(abs(a["size"][:2] - b["size"][:2])) <= .05)


def column_groups(objects):
    groups = []
    for obj in objects:
        if obj["type"] != "column" or obj.get("profile") != "I":
            continue
        for group in groups:
            if all(compatible(obj, member) for member in group):
                group.append(obj)
                break
        else:
            groups.append([obj])
    return groups


def plane(values, expected):
    # Find the dominant measured face near the expected plane.
    bins = expected + np.arange(-.045, .046, .005)
    counts = np.histogram(values, bins)[0]
    index = np.convolve(counts, np.ones(3), mode="valid").argmax()
    close = values[(values >= bins[index]) & (values < bins[index + 3])]
    return np.median(close) if len(close) >= 6 else np.nan


def measure(strip, width, depth, levels=None):
    x, y = strip[:, :2].T
    if levels is None:
        web = plane(x[abs(y) < depth * .34], 0.)
        lateral = (abs(x - web) > .03) & (abs(x - web) <= width / 2)
        levels = np.array([web, plane(y[lateral], -depth / 2), plane(y[lateral], depth / 2)])
    web, low, high = levels
    if not np.isfinite(levels).all() or abs(high - low - depth) > .05:
        return
    masks = [(abs(x - web) < .014) & (y > low + .02) & (y < high - .02)]
    for level in (low, high):
        masks.append((abs(y - level) < .014) & (abs(x - web) > .03) & (abs(x - web) <= width / 2))
    errors = []
    for mask, distance, across, extent in zip(
            masks, (x - web, y - low, y - high), (y, x, x), (depth * .28, width * .18, width * .18)):
        if mask.sum() < 6 or np.ptp(across[mask]) < extent or np.ptp(strip[mask, 2]) < .09:
            return
        residual = abs(distance[mask])
        if np.median(residual) > .007:
            return
        errors.append(residual)
    return levels, np.concatenate(errors)


def intervals(group, bottom, top):
    cursor = bottom
    for item in sorted(group, key=lambda o: o["center"][2] - o["length"] / 2):
        z, half = item["center"][2], item["length"] / 2
        if z - half > cursor:
            yield cursor, z - half
        cursor = max(cursor, z + half)
    if top > cursor:
        yield cursor, top


def runs(indices):
    indices = np.asarray(indices, dtype=int)
    for part in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
        if len(part) >= 3:
            yield part


def trace_columns(objects, points):
    """Use complete profiles as templates and append only measured runs."""
    for number, group in enumerate(column_groups(objects), 1):
        key = f"C{number}"
        for item in group:
            item["columnGroup"] = key
        if len(group) < 2:
            continue
        basis = group[0]["basis"]
        width, depth = np.median([item["size"][:2] for item in group], axis=0)
        origin = np.median([item["center"] for item in group], axis=0)
        origin[2] = 0.
        radius = np.hypot(width, depth) / 2 + .08
        near = points[(abs(points[:, 0] - origin[0]) <= radius) & (abs(points[:, 1] - origin[1]) <= radius)]
        if not len(near):
            continue
        local = (near - origin) @ basis
        for start, stop in intervals(group, local[:, 2].min(), local[:, 2].max()):
            if stop - start < .75:
                continue
            edges = np.linspace(start, stop, int(np.ceil((stop - start) / .25)) + 1)
            inside = local[(local[:, 2] >= start) & (local[:, 2] < stop)]
            ordered = inside[np.argsort(inside[:, 2])]
            strips = np.split(ordered, np.searchsorted(ordered[:, 2], edges[1:-1]))
            hits = [measure(strip, width, depth) for strip in strips]
            for run in runs([i for i, hit in enumerate(hits) if hit is not None]):
                # Choose an observed level per plane. A median halfway between
                # opposite flange faces can fall inside the steel.
                values = np.array([hits[i][0] for i in run])
                cost = abs(values[:, None, :] - values[None, :, :]).sum(axis=1)
                levels = values[cost.argmin(axis=0), np.arange(3)]
                # Recheck each strip against the same three fitted planes.
                checks = {i: measure(strips[i], width, depth, levels) for i in run}
                for part in runs([i for i in run if checks[i] is not None]):
                    a, b = edges[part[0]], edges[part[-1] + 1]
                    web, low, high = levels
                    center = origin + basis @ np.array([web, (low + high) / 2, (a + b) / 2])
                    errors = np.concatenate([checks[i][1] for i in part])
                    objects.append(dict(type="column", profile="I", id=len(objects) + 1,
                                        method="trace", columnGroup=key, center=center,
                                        size=np.array([width, high - low, b - a]), length=b - a,
                                        basis=basis, axis=basis[:, 2], support=len(errors),
                                        residual=np.median(errors), strips=len(part),
                                        templateIds=[o["id"] for o in group],
                                        webThickness=None, flangeThickness=None))
