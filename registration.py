"""Rigid alignment for overlapping, approximately upright industrial scans in metres."""
import numpy as np
from scipy import fft, ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from geometry import frame


def spatial_sample(p, cell, limit):
    keys = np.floor((p-p.min(0))/cell).astype(np.int64)
    keys = np.ravel_multi_index(keys.T, keys.max(0)+1)
    ids = np.unique(keys, return_index=True)[1]
    if len(ids) > limit:
        ids = np.random.default_rng(42).choice(ids, limit, replace=False)
    return p[ids]


def canonical(points):
    # Estimate up from near-horizontal surfaces. The frame yaw is modulo 90°.
    _, normals, heading = frame(points)
    normals = normals @ heading.T
    valid = abs(normals[:, 2]) > .99
    if valid.sum() < 60:
        raise ValueError("Слишком мало горизонтальных поверхностей для привязки")
    flat = normals[valid]
    up = np.median(flat * np.sign(flat[:, 2:]), axis=0)
    up /= np.linalg.norm(up)
    lateral = np.cross(up, heading[:, 0])
    lateral /= np.linalg.norm(lateral)
    basis = np.column_stack((np.cross(lateral, up), lateral, up))
    return basis, normals


def occupancy(xyz, cell=.20, size=96):
    idx = np.floor(xyz/cell).astype(int) + size//2
    idx = idx[((idx>=0) & (idx<size)).all(1)]
    grid = np.zeros((size,)*3, dtype="f4")
    grid[tuple(idx.T)] = 1.
    # Pad the grid to avoid circular matches in the search range.
    return fft.rfftn(grid, s=(144,)*3, workers=2)


def hypotheses(fixed, moving):
    for k in range(4):
        turn = Rotation.from_euler("z", 90*k, degrees=True).as_matrix()
        source = occupancy(moving.local @ turn.T)
        scores = fft.irfftn(fixed.spectrum * source.conj(), workers=2)
        window = np.arange(-46, 47)
        scores = scores[np.ix_(window,window,window)]
        scores = ndimage.gaussian_filter(scores, .65)
        for _ in range(3):
            peak = np.array(np.unravel_index(scores.argmax(), scores.shape))
            score = float(scores[tuple(peak)])
            shift = (peak-46)*.20
            rot = fixed.basis @ turn @ moving.basis.T
            offset = fixed.center + fixed.basis @ shift - rot @ moving.center
            yield score, rot, offset
            scores[tuple(slice(max(0,i-3),i+4) for i in peak)] = 0


class Scan:
    def __init__(self, points):
        if len(points) < 500 or not np.isfinite(points).all():
            raise ValueError("Для регистрации требуется минимум 500 точек с конечными координатами")
        if np.max(np.ptp(points, axis=0)) > 250:
            raise ValueError('Ограничьте каждое облако участком до 250 м')
        self.center = np.median(points, axis=0)
        self.points = spatial_sample(points, .038, 70000)
        if len(self.points) < 500:
            raise ValueError("Недостаточно пространственно разделённых точек")
        self.basis, self.normals = canonical(self.points)
        self.local = (self.points - self.center) @ self.basis
        self.local = self.local[abs(self.normals @ self.basis[:, 2]) < .94]
        self.spectrum = occupancy(self.local)
        self.tree = cKDTree(self.points)


def refine(fixed, moving, rot, shift):
    # Point-to-plane ICP, progressively tighten neighbour distance and
    # downweight the largest normal residuals.
    steps = 0
    for radius, stride, count in ((.26, 4, 10), (.10, 2, 8), (.055, 1, 6)):
        src = moving.points[::stride]
        for _ in range(count):
            p = src @ rot.T + shift
            d, j = fixed.tree.query(p, distance_upper_bound=radius, workers=4)
            valid = np.isfinite(d)
            p, j = p[valid], j[valid]
            n = fixed.normals[j]
            source_n = moving.normals[::stride][valid] @ rot.T
            keep = abs(np.einsum("ij,ij->i", n, source_n)) > .90
            if keep.sum() < 100:
                return None
            p, n, j = p[keep], n[keep], j[keep]
            dist = np.einsum("ij,ij->i", fixed.points[j]-p, n)
            w = 1 / np.sqrt(1 + (dist/(radius*.27))**2)
            jac = np.column_stack((np.cross(p-fixed.center, n), n))
            delta, _, rank, sing = np.linalg.lstsq(jac*w[:,None], dist*w, rcond=None)
            if rank < 6 or sing[-1] < .005*sing[0]:
                return None
            dr = Rotation.from_rotvec(delta[:3]).as_matrix()
            rot, shift = dr @ rot, dr @ (shift-fixed.center) + fixed.center + delta[3:]
            steps += 1
            if np.linalg.norm(delta[:3]) < .00004 and np.linalg.norm(delta[3:]) < .00025:
                break
    return rot, shift, steps


def align(fixed, moving):
    options = sorted(hypotheses(fixed, moving), key=lambda h:-h[0])
    accepted = []
    for score, rot, shift in options[:4]:
        if score < .65*options[0][0]:
            break
        fit = refine(fixed, moving, rot, shift)
        if fit is None:
            continue
        rot, shift, steps = fit
        d, j = fixed.tree.query(moving.points @ rot.T + shift, distance_upper_bound=.06, workers=4)
        src = np.isfinite(d)
        dst = j[src]
        if len(dst) < 200:
            continue
        overlap = min(src.mean(), len(np.unique(dst))/len(fixed.points))
        residual = np.median(d[src])
        n = fixed.normals[dst]
        a = moving.normals[src] @ rot.T
        delta = moving.points[src] @ rot.T + shift - fixed.points[dst]
        keep = (abs(np.einsum("ij,ij->i", n, a)) > .94) & (abs(np.einsum("ij,ij->i", n, delta)) < .012)
        _, ii = np.unique(dst[keep], return_index=True)
        evidence = n[keep][ii]
        eig = np.linalg.eigvalsh(evidence.T @ evidence)
        # A large flat floor, or a wall repeated across bays, can give
        # many close matches but weak information in one or two directions.
        if len(evidence) < 150 or eig[0] < .18*eig[-1]:
            continue
        quality = float(eig[0] / min(len(moving.points), len(fixed.points)))
        accepted.append((quality, overlap, residual, rot, shift, steps))
    accepted.sort(key=lambda t: -t[0])
    if not accepted or accepted[0][0] < .005 or accepted[0][1] < .065:
        raise ValueError("Недостаточно перекрытия для надёжной регистрации")
    quality, overlap, residual, rot, shift, steps = accepted[0]
    for alt, _, _, r, t, _ in accepted[1:]:
        if alt > .70*quality and (np.linalg.norm(r-rot) > .05 or np.linalg.norm(t-shift) > .15):
            raise ValueError("Неоднозначное совмещение. Выберите другую опорную станцию")
    return rot, shift, dict(overlap=float(overlap), normalSupport=quality, medianDistance=float(residual), iterations=steps)


def raw_station(station):
    from dataclasses import replace
    from recap import read_cloud
    # Deliberately omit the RCP rotation and translation from registration.
    p, _ = read_cloud(replace(station, angles=(0., 0., 0.)), limit=200000)
    return p[np.linalg.norm(p, axis=1) <= 10.]


def station_rotation(station):
    return Rotation.from_euler("xyz", station.angles, degrees=True).as_matrix()


def compare_rcp(fixed, moving, rot, shift):
    base = station_rotation(fixed)
    reference = base.T @ station_rotation(moving)
    offset = base.T @ np.subtract(moving.origin, fixed.origin)
    angle = Rotation.from_matrix(rot @ reference.T).magnitude()
    return dict(translationMm=float(1000*np.linalg.norm(shift-offset)),
                rotationDeg=float(np.rad2deg(angle)))


def transform(rot, shift):
    result = np.eye(4)
    result[:3,:3] = rot
    result[:3,3] = shift
    return result.tolist()


def register_inputs(args, external, root):
    """Align each extra scan directly to the anchor. Never mask a failed pair."""
    import base64
    from pathlib import Path

    if args.station:
        from recap import catalog
        stations = catalog(root)[0]
        names = [args.station] + args.align
        missing = [k for k in names if k not in stations]
        if missing:
            raise ValueError(f"Нет станций {missing}")
        anchor = stations[names[0]]
        base = station_rotation(anchor)
        origin = np.asarray(anchor.origin)
        def read(i):
            station = stations[names[i]]
            return raw_station(station), np.zeros(3), station.count
    else:
        paths = [args.cloud] + [Path(p) for p in args.align]
        names = [p.name for p in paths]
        base = np.eye(3)
        def read(i):
            return external(paths[i], args.units)

    if len(set(names)) != len(names):
        raise ValueError("Имена сканов должны быть различны")
    anchor_points, anchor_origin, total = read(0)
    if not args.station:
        origin = anchor_origin
    fixed = Scan(anchor_points)
    merged, reports, previews = [], [], []
    def preview(p):
        return base64.b64encode(np.ascontiguousarray(p, dtype="<f4")).decode("ascii")

    for i, name in enumerate(names):
        if i == 0:
            points, offset = anchor_points, anchor_origin
            rot, shift, info = np.eye(3), np.zeros(3), {}
        else:
            points, offset, count = read(i)
            total += count
            try:
                rot, shift, info = align(fixed, Scan(points))
            except ValueError as exc:
                raise ValueError(f"{name} → {names[0]}: {exc}") from exc
            if args.station:
                info["rcpComparison"] = compare_rcp(anchor, stations[name], rot, shift)
            print(name, "→", names[0], info, flush=True)
        aligned = (points @ rot.T + shift) @ base.T
        merged.append(aligned)
        # Input is sensor-local XYZ for RCS and uncentred metres for files.
        matrix = transform(base @ rot, origin + base @ (shift - rot @ offset))
        reports.append(dict(name=name, points=len(points), toProject=matrix, **info))
        step = max(1, (len(points)+29999)//30000)
        previews.append(dict(name=name, before=preview(points[::step] @ base.T),
                             after=preview(aligned[::step])))
    return np.concatenate(merged), origin, total, reports, previews
