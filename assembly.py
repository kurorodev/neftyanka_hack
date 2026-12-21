"""Station-level geometry cache for a common-frame model of the site."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from geometry import frame, pipes, surfaces
from columns import trace_columns
from profiles import profiles
from recap import catalog, read_cloud

ROOT = Path(__file__).resolve().parent


def cache_path(station):
    stat = station.archive.stat()
    key = sha256(repr((station, stat.st_mtime_ns, stat.st_size)).encode()).hexdigest()[:16]
    return ROOT / ".cache" / "parts-v1" / f"{station.name}-{key}.npz"


def extract(station):
    path = cache_path(station)
    if path.exists():
        return path
    cloud, _ = read_cloud(station, limit=145000)
    cloud = cloud[np.linalg.norm(cloud, axis=1) < 19]
    objects = []
    sections = {}
    rotation = np.eye(3)
    rng = np.random.default_rng(42)
    if len(cloud) >= 100:
        xyz, normals, rotation = frame(cloud)
        for axis in range(3):
            objects.extend(surfaces(xyz, normals, axis, rotation))
            for obj in pipes(xyz, normals, axis, rotation, rng, budget=18000):
                points = obj.pop("section")
                if len(points) > 512:
                    points = rng.choice(points, 512, replace=False)
                sections[str(len(objects))] = points.astype("f4")
                objects.append(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps(objects, default=lambda v: v.tolist(), allow_nan=False)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        np.savez_compressed(out, objects=metadata, rotation=rotation, sampled=len(cloud), **sections)
    Path(out.name).replace(path)
    return path


def prepare(stations, progress=print):
    pending = [s for s in stations.values() if not cache_path(s).exists()]
    if pending:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i, path in enumerate(pool.map(extract, pending), 1):
                progress(f"Геометрия {i}/{len(pending)} · {path.stem.split('-')[0]}")


def block_stations(stations):
    anchor = stations.get("S095")
    if anchor is None:
        return []
    return [s for s in stations.values() if s.count > 10000 and
            np.linalg.norm(np.subtract(s.origin, anchor.origin)) < 14]


def block_cloud(stations, progress):
    from skin import triangulate
    anchor = stations["S095"]
    sources = block_stations(stations)
    prepare({s.name: s for s in sources}, progress)
    with np.load(cache_path(anchor)) as data:
        basis = data["rotation"]
    clouds, meshes = [], []
    for i, station in enumerate(sources, 1):
        progress(f"Поверхности {i}/{len(sources)} · {station.name}")
        offset = np.subtract(station.origin, anchor.origin)
        local, _ = read_cloud(station, limit=580000)
        relative = local + offset
        # A common oriented crop through multiple storeys of the S095 cluster.
        inside = (abs(relative @ basis) <= [8.5, 7.5, 10.8]).all(axis=1)
        vertices, triangles = triangulate(local[inside], 384)
        meshes.append((vertices + offset, triangles))
        clouds.append(relative[inside])
    return np.concatenate(clouds), meshes, sources, basis


def station_parts(sources, origin, model):
    for station in sources:
        with np.load(cache_path(station)) as data:
            rotation = data["rotation"]
            for idx, obj in enumerate(json.loads(data["objects"].item())):
                obj["station"] = station.name
                obj["method"] = "geometry"
                obj["center"] = np.asarray(obj["center"])
                if obj["type"] == "pipe":
                    obj["axis"] = np.asarray(obj["axis"])
                    basis = np.asarray(obj.pop("basis"))
                    if model is not None:
                        from generator import refine
                        section = data[str(idx)]
                        # Compare the baseline and proposals on the same cached sample.
                        delta = section - obj["center"] @ basis
                        obj["residual"] = np.median(abs(np.linalg.norm(delta, axis=1) - obj["radius"]))
                        refine(model, obj, section, basis)
                else:
                    obj["basis"] = rotation
                    obj["size"] = np.asarray(obj["size"])
                obj["center"] += np.subtract(station.origin, origin)
                yield obj


def duplicate(obj, other):
    if obj["type"] != other["type"]:
        return False
    delta = obj["center"] - other["center"]
    if obj["type"] == "pipe":
        if abs(obj["axis"] @ other["axis"]) < .999 or abs(obj["radius"] - other["radius"]) > .014:
            return False
        along = delta @ obj["axis"]
        return (np.linalg.norm(delta - along * obj["axis"]) < .027 and
                abs(along) < abs(obj["length"] - other["length"]) / 2 + .2 * min(obj["length"], other["length"]))
    axis = obj["size"].argmin()
    if axis != other["size"].argmin() or abs(obj["basis"][:, axis] @ other["basis"][:, axis]) < .999:
        return False
    local = abs(delta @ obj["basis"])
    overlap = np.minimum((obj["size"] + other["size"]) / 2 - local, np.minimum(obj["size"], other["size"]))
    return local[axis] < .035 and np.maximum(0, np.delete(overlap, axis)).prod() > .83 * min(obj["area"], other["area"])


def combine(objects):
    from scipy.spatial import cKDTree
    if not objects:
        return []
    objects.sort(key=lambda o: o.get("length", o.get("area")), reverse=True)
    tree = cKDTree([obj["center"] for obj in objects])
    skipped = set()
    kept = []
    for i, obj in enumerate(objects):
        if i in skipped:
            continue
        radius = obj["length"] if obj["type"] == "pipe" else np.linalg.norm(obj["size"])
        for j in tree.query_ball_point(obj["center"], radius + .05):
            if j > i and j not in skipped and duplicate(obj, objects[j]):
                skipped.add(j)
        kept.append(obj)
    kept.sort(key=lambda obj: obj["type"] != "pipe")
    for idx, obj in enumerate(kept, 1):
        obj["id"] = idx
    return kept


def block_parts(points, sources, origin, model, basis):
    from scipy.spatial import cKDTree
    half = np.array([8.5, 7.5, 10.8])
    retained = []
    for obj in station_parts(sources, origin, model):
        local = obj["center"] @ basis
        is_pipe = obj["type"] == "pipe"
        if is_pipe:
            axis = np.argmax(abs(obj["axis"] @ basis))
            size = np.eye(3)[axis] * obj["length"]
        else:
            size = obj["size"]
        low = np.maximum(-half, local - size / 2)
        high = np.minimum(half, local + size / 2)
        if (high < low).any():
            continue
        obj["center"] = basis @ ((low + high) / 2)
        if is_pipe:
            obj["length"] = high[axis] - low[axis]
            if obj["length"] < .35:
                continue
        else:
            obj["basis"] = basis
            obj["size"] = high - low
            obj["area"] = np.prod(np.delete(obj["size"], size.argmin()))
            if obj["area"] < .4:
                continue
        retained.append(obj)

    # Equal spatial sampling reduces the bias toward surfaces close to each scanner.
    cells = np.floor(points / .035).astype(np.int32)
    cells -= cells.min(0)
    keys = np.ravel_multi_index(cells.T, cells.max(0) + 1)
    sample = points[np.unique(keys, return_index=True)[1]] @ basis
    _, normals, rotation = frame(sample)
    normals = normals @ rotation.T
    rng = np.random.default_rng(42)
    for axis in range(3):
        for obj in pipes(sample, normals, axis, basis, rng):
            section = obj.pop("section")
            cross_basis = obj.pop("basis")
            obj["method"] = "geometry"
            if model is not None:
                from generator import refine
                refine(model, obj, section, cross_basis)
            retained.append(obj)

    # Extend along the measured cylindrical surface only while successive
    # 12 cm slices show a consistent arc. A gap terminates the run.
    faces = list(narrow_faces(sample, normals, basis))
    fitted = []
    xyz = points[::3] @ basis
    for axis in range(3):
        uv = np.delete(xyz, axis, 1)
        tree = cKDTree(uv)
        fitted.extend(profiles(faces, basis, xyz, tree, axis))
        for obj in retained:
            if obj["type"] != "pipe" or abs(obj["axis"] @ basis[:, axis]) < .999:
                continue
            center = obj["center"] @ basis
            cross = np.delete(center, axis)
            ids = tree.query_ball_point(cross, obj["radius"] + .013)
            offsets = uv[ids] - cross
            error = abs(np.linalg.norm(offsets, axis=1) - obj["radius"])
            valid = error < min(.012, .15 * obj["radius"])
            z = xyz[ids, axis][valid]
            angles = np.arctan2(offsets[valid, 1], offsets[valid, 0])
            bins = np.arange(-half[axis], half[axis] + .12, .12)
            hist = np.histogram2d(z, angles, bins=(bins, np.linspace(-np.pi, np.pi, 17)))[0]
            supported = (hist > 0).sum(axis=1) >= 3
            lo, hi = center[axis] + np.array([-.5, .5]) * obj["length"]
            left, right = np.searchsorted(bins, [lo, hi])
            while left > 0 and supported[left - 1]:
                left -= 1
            while right < len(supported) and supported[right]:
                right += 1
            lo = max(-half[axis], min(lo, bins[left]))
            hi = min(half[axis], max(hi, bins[right]))
            if hi - lo > obj["length"] + .12:
                obj["center"] += basis[:, axis] * ((lo + hi) / 2 - center[axis])
                obj["axis"] = basis[:, axis]
                obj["length"] = hi - lo
                selected = (lo <= z) & (z <= hi)
                obj["support"] = int(selected.sum())
                obj["residual"] = np.median(error[valid][selected])
    objects = combine(retained + faces)
    # Only retain profiles whose source web survived duplicate suppression.
    for face, profile in fitted:
        if "id" in face:
            profile.update(id=len(objects) + 1, sourceFaceId=face["id"])
            objects.append(profile)
    trace_columns(objects, points)
    from steel_ends import refine_steel
    refine_steel(objects, points)
    return objects


def narrow_faces(sample, normals, basis, flange_seeds=None):
    """Find long, narrow planar faces using the joint cloud of the block."""
    from scipy import ndimage
    for axis in range(3):
        aligned = sample[abs(normals[:, axis]) > .99]
        if len(aligned) < 150:
            continue
        levels = aligned[:, axis]
        lo = levels.min()
        bins = np.rint((levels - lo) / .025).astype(int)
        counts = np.bincount(bins)
        peaks = (counts == ndimage.maximum_filter1d(counts, 5)) & (counts >= 120)
        for k in np.flatnonzero(peaks):
            plane = lo + k * .025
            part = aligned[abs(levels - plane) < .023]
            uv = np.delete(part, axis, 1)
            lower = uv.min(0)
            cells = ((uv - lower) / .075).astype(int) + 1
            grid = np.zeros(cells.max(0) + 2, bool)
            grid[tuple(cells.T)] = True
            labels, _ = ndimage.label(ndimage.binary_closing(grid))
            ids = labels[tuple(cells.T)]
            for label in np.flatnonzero(np.bincount(ids) >= 55):
                if not label:
                    continue
                section = part[ids == label]
                low, high = np.percentile(section, [1, 99], axis=0)
                size = high - low
                length, width = sorted(np.delete(size, axis), reverse=True)
                regular = .055 <= width < .32 and length >= 5*width
                seed = flange_seeds is not None and .11 <= width <= .48 and length >= 3*width
                if length < 1.25 or not (regular or seed):
                    continue
                bins = np.histogram(section[:, size.argmax()], bins=14)[0]
                if (bins >= 2).sum() < 12:
                    continue
                center = (high + low) / 2
                center[axis] = np.median(section[:, axis])
                size[axis] = 0.
                face = dict(type="member", center=basis @ center, size=size, basis=basis,
                           area=length * width, support=len(section), method="geometry",
                           residual=np.median(abs(section[:, axis] - center[axis])))
                if seed and face["residual"] <= .006:
                    flange_seeds.append(face)
                if regular:
                    yield face


if __name__ == "__main__":
    prepare(catalog(ROOT)[0])
