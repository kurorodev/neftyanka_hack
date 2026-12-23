"""Gravity-aligned scan registration using measured member axes (metres)."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from scan_fusion import compare_model

TYPES = ("pipe", "column", "beam")


def rotation(angle):
    return Rotation.from_euler("z", angle, degrees=True).as_matrix()


def measured_axes(cloud, seeds=None):
    """Use the workstation measurements, or run the geometry detector on standalone XYZ."""
    if len(cloud) < 100:
        return []
    origin = np.zeros(3)
    if not seeds:
        from scan_to_bim import reconstruct_local
        origin = np.median(cloud, axis=0)
        raw, _ = reconstruct_local("XYZ", cloud-origin, origin, use_model=False)
        seeds = raw["objects"]
    members = []
    for s in seeds:
        kind = s["type"]
        if kind not in TYPES or s.get("inferred") or s.get("method") in ("steel-gap", "scan-link", "frame-inference"):
            continue
        length = float(s["length"])
        axis, center = np.asarray(s["axis"], float), np.asarray(s["center"], float)
        if (axis.shape != (3,) or center.shape != (3,) or not np.isfinite(center).all()
                or not np.isclose(np.linalg.norm(axis), 1., atol=1e-8, rtol=0)
                or not .45 <= length <= 250):
            continue
        o = dict(id="S"+str(s["id"]), type=kind, center=center+origin, axis=axis, length=length)
        if kind == "pipe":
            if not .02 <= float(s["radius"]) <= 1.5:
                continue
            o["radius"] = float(s["radius"])
        else:
            basis = np.asarray(s.get("basis"), float)
            size = np.asarray(s.get("size"), float)
            if (basis.shape != (3, 3) or size.shape != (3,) or not np.all((size[:2] > .04) & (size[:2] <= 2))
                    or not np.allclose(basis.T@basis, np.eye(3), atol=1e-7)
                    or np.linalg.det(basis) < 0 or not np.allclose(basis[:, 2], axis, atol=1e-7)):
                continue
            o.update(profile="I", size=[float(size[0]), float(size[1]), length], basis=basis)
        members.append(o)
    members.sort(key=lambda o: -o["length"])
    # Bound the extra pass even for large files.
    for o in members[:min(100, 12000000//len(cloud))]:
        if o["type"] == "pipe" and abs(o["axis"][2]) < 1e-6:
            refine_heading(o, cloud)
    return members[:300]


def refine_heading(o, points):
    # A long cylinder constrains heading even if its measured endpoints were clipped.
    axis = o["axis"]
    side = np.cross([0, 0, 1], axis)
    delta = points-o["center"]
    u, v, t = delta@side, delta[:, 2], delta@axis
    take = (abs(t) < o["length"]*.48) & (abs(np.hypot(u, v)-o["radius"]) < .030)
    if take.sum() < 80:
        return
    u, v, t = (a[take][::max(1, int(take.sum())//2000)] for a in (u, v, t))
    fit = least_squares(lambda x: np.hypot(u-x[0]-x[2]*t, v-x[1])-o["radius"],
                        np.zeros(3), loss="soft_l1", f_scale=.003)
    good = abs(fit.fun) < .008
    if (fit.success and good.mean() > .65 and np.ptp(t[good]) > .6*o["length"]
            and abs(fit.x[2]) < .02 and np.linalg.norm(fit.x[:2]) < .02):
        o["center"] += fit.x[0]*side + [0, 0, fit.x[1]]
        o["axis"] = rotation(np.degrees(np.arctan(fit.x[2])))@axis


def compatible(a, b):
    if a["type"] != b["type"] or not .68 <= a["length"]/b["length"] <= 1.12:
        return False
    if a["type"] == "pipe":
        return abs(a["radius"]-b["radius"]) <= max(.01, .08*b["radius"])
    return max(abs(a["size"][k]-b["size"][k]) for k in (0, 1)) < .04


def hypotheses(measured, design, pivot, *, sparse=False):
    # A horizontal, unoriented member admits two headings. Cluster implied poses,
    # retaining only one vote per measured and design axis in each cluster.
    pairs, votes = [], []
    for a in measured:
        if abs(a["axis"][2]) > .05:
            continue
        for b in design:
            if abs(b["axis"][2]) > .05 or not compatible(a, b):
                continue
            angle = np.arctan2(*b["axis"][1::-1])-np.arctan2(*a["axis"][1::-1])
            for yaw in (angle, angle+np.pi):
                rot = rotation(np.degrees(yaw))
                target = b["center"]-rot@(a["center"]-pivot)
                votes.append([*target, 16*np.cos(yaw), 16*np.sin(yaw)])
                pairs.append((a, b, yaw))
            if len(pairs) > 16000:
                raise ValueError("Слишком много похожих осей. Ограничьте участок или задайте привязку вручную.")
    if not votes:
        return
    tree = cKDTree(votes)
    scores = tree.query_ball_point(votes, .36, return_length=True)
    used = set()
    for i in np.argsort(-scores):
        if scores[i] < (2 if sparse else 3):
            break
        if i in used:
            continue
        neighbors = tree.query_ball_point(votes[i], .36)
        used.update(neighbors)
        taken, assigned, group = set(), set(), []
        for j in sorted(neighbors, key=lambda k: np.linalg.norm(tree.data[k]-tree.data[i])):
            a, b, yaw = pairs[j]
            if a["id"] in taken or b["id"] in assigned:
                continue
            taken.add(a["id"])
            assigned.add(b["id"])
            group.append((a, b))
        if sparse and len(group) >= 2:
            yield group, pairs[i][2], pivot, np.median(tree.data[neighbors, :3], axis=0)
            continue
        if len(group) < 3:
            continue
        # A set of parallel axes cannot determine longitudinal translation.
        axes = np.array([b["axis"] for a, b in group])
        if np.linalg.svd(axes, compute_uv=False)[1] < .45:
            continue
        yield group, pairs[i][2], pivot, np.median(tree.data[neighbors, :3], axis=0)


def solve(group, angle, pivot, target):
    # Discard axial end errors from cropped scan members; weight each member equally.
    dst = np.array([b["center"] for a, b in group])
    axis = np.array([b["axis"] for a, b in group])
    src = np.array([a["center"]-pivot for a, b in group])
    measured = np.array([a["axis"] for a, _ in group])
    def error(pos):
        delta = src@rotation(np.degrees(pos[0])).T + pos[1:] - dst
        return delta-(delta*axis).sum(1)[:, None]*axis
    def constraints(pos):
        directions = measured@rotation(np.degrees(pos[0])).T
        return np.r_[error(pos).ravel(), (np.cross(directions, axis)*2).ravel()]
    fit = least_squares(constraints, [angle, *target], loss="soft_l1",
                        f_scale=.005, bounds=([angle-.025]+[-np.inf]*3, [angle+.025]+[np.inf]*3))
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 4:
        return None
    residual = np.linalg.norm(error(fit.x), axis=1)
    good = residual < .080
    if good.sum() < 3 or np.linalg.svd(axis[good], compute_uv=False)[1] < .45:
        return None
    return (int(good.sum()), float(np.median(residual[good])), np.degrees(fit.x[0]) % 360,
            fit.x[1:]-pivot, [b["id"] for ok, (_, b) in zip(good, group) if ok])


def guided_pose(angle, pivot, target, design, cloud):
    """Use a pair only to seed a search; independent surface evidence must constrain XYZ."""
    if len(design) < 4:
        return None
    local = cloud-pivot
    for _ in range(3):
        points = local@rotation(np.degrees(angle)).T+target
        rows = compare_model(dict(objects=design), points)
        hits = [(o, r) for o, r in zip(design, rows, strict=True) if r["valid"] and r["mm"] < 90]
        if len(hits) < 4 or np.linalg.svd([o["axis"] for o, _ in hits], compute_uv=False)[1] < .45:
            return None
        if sum(r["mm"] < 40 for _, r in hits) < 3:
            return None
        projections, residuals = [], []
        for o, r in hits:
            axis = np.asarray(o["axis"])
            # Measured offsets constrain only the plane normal to each axis.
            plane = np.eye(3)-np.outer(axis, axis)
            lever = np.cross([0, 0, 1], np.asarray(o["center"])-target)
            projections.append(np.column_stack((plane@lever, plane)))
            residuals.extend(r["shift"])
        matrix = np.vstack(projections)
        # A regular rack may constrain translation but give no extra information
        # on yaw from the midpoints. Keep the measured heading in that case.
        if np.linalg.matrix_rank(matrix[:, 1:]) < 3:
            return None
        if np.linalg.matrix_rank(matrix) < 4:
            matrix = np.vstack((matrix, [1., 0., 0., 0.]))
            residuals.append(0.)
        delta = least_squares(lambda x: matrix@x+np.array(residuals)/1000, np.zeros(4),
                              loss="soft_l1", f_scale=.004).x
        if abs(delta[0]) > .015 or np.linalg.norm(delta[1:]) > .10:
            return None
        angle += delta[0]
        target = target+delta[1:]
    return (len(hits), float(np.median([r["mm"] for o, r in hits]))/1000,
            np.degrees(angle)%360, target-pivot, [o["id"] for o, r in hits])


def align(scene, measured, cloud, pivot):
    design = [o for o in scene["objects"] if o["type"] in TYPES]
    poses = []
    for i, hypothesis in enumerate(hypotheses(measured, design, pivot)):
        if i >= 48:
            break
        pose = solve(*hypothesis)
        if pose and pose[1] < .04:
            poses.append(pose)
    guided = not poses
    if guided and len(design) <= 150:
        for i, hypothesis in enumerate(hypotheses(measured, design, pivot, sparse=True)):
            if i >= 8:
                break
            pose = guided_pose(*hypothesis[1:], design, cloud)
            if pose and pose[1] < .025:
                poses.append(pose)
    poses.sort(key=lambda p: (-p[0], p[1]))
    failed = "Привязка не подтверждена. Нужны три совпадающие оси хотя бы двух направлений. Проверьте проект или совместите вручную."
    if not poses:
        raise ValueError(failed)
    count, residual, angle, shift, ids = poses[0]
    for n, err, other, offset, _ in poses[1:]:
        if (n >= .85*count and err < residual+.015 and
                (abs((other-angle+180)%360-180) > 1 or np.linalg.norm(offset-shift) > .10)):
            raise ValueError("Нашлось несколько похожих положений. Уточните привязку вручную.")
    rot = rotation(angle)
    transformed = (cloud-pivot)@rot.T + pivot + shift
    checks = compare_model(dict(objects=[o for o in design if o["id"] in ids]), transformed)
    checked = [r for r in checks if r["valid"] and r["mm"] <= 90]
    valid = {r["id"] for r in checked}
    if len(checked) < max(4 if guided else 3, count*.55) or np.linalg.svd(
            [o["axis"] for o in design if o["id"] in valid], compute_uv=False)[1] < .45:
        raise ValueError(failed)
    return dict(method="surface" if guided else "axes", yawDegrees=float((angle+180)%360-180), offsetMM=(shift*1000).tolist(),
                origin=pivot.tolist(), matches=sorted(valid),
                medianMM=float(np.median([r["mm"] for r in checked])))


def transform(members, cloud, alignment):
    pivot = np.asarray(alignment["origin"], float)
    shift = np.asarray(alignment["offsetMM"], float)/1000
    rot = rotation(alignment["yawDegrees"])
    for o in members:
        o["center"] = (o["center"]-pivot)@rot.T + pivot + shift
        o["axis"] = rot@o["axis"]
        if "basis" in o:
            o["basis"] = rot@o["basis"]
    return (cloud-pivot)@rot.T + pivot + shift


def overlaps(o, others):
    for ref in others:
        if ref["type"] not in TYPES:
            continue
        axis = np.asarray(ref["axis"])
        if abs(axis@o["axis"]) < .985:
            continue
        delta = o["center"]-ref["center"]
        along = delta@axis
        if abs(along) > .5*(o["length"]+ref["length"])+.05:
            continue
        # A nearby parallel run can be a displaced design member or several
        # observed fragments of the same axis. Do not silently duplicate it.
        clearance = max(.20, o.get("radius", 0)+ref.get("radius", 0))
        if np.linalg.norm(delta-along*axis) < clearance:
            return True
    return False


def additions(scene, cloud, members, rows):
    if sum(r["valid"] for r in rows) < 3:
        return []
    design = scene["objects"]
    novel = [o for o in members if not overlaps(o, design)]
    if not novel:
        return []
    if len(set(o["id"] for o in novel)) != len(novel):
        raise ValueError("Повтор идентификатора измеренного элемента.")
    checks = compare_model(dict(objects=novel), cloud)
    proposals = []
    for o, check in zip(novel, checks, strict=True):
        if not check["valid"] or check["mm"] > 20 or check["residual"] > 5:
            continue
        o = dict(o, center=o["center"]+np.array(check["shift"])/1000,
                 method="scan-addition", support=check["count"], residual=check["residual"]/1000)
        if overlaps(o, design) or overlaps(o, proposals):
            continue
        proposals.append({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in o.items()})
    return proposals


def evaluate(scene, cloud, options):
    if (cloud.ndim != 2 or cloud.shape[1] != 3 or not 30 <= len(cloud) <= 400000
            or not np.isfinite(cloud).all()):
        raise ValueError("Для сверки нужно от 30 до 400 000 точек XYZ в метрах.")
    if np.max(np.ptp(cloud, axis=0)) > 500:
        if options.get("auto"):
            raise ValueError("Для автопривязки выберите участок до 500 м.")
        return cloud, compare_model(scene, cloud), None, []
    members = measured_axes(cloud, options.get("seeds"))
    alignment = None
    if options.get("auto"):
        pivot = np.asarray(options.get("pivot", np.median(cloud, axis=0)), float)
        if pivot.shape != (3,) or not np.isfinite(pivot).all():
            raise ValueError("Проверьте начало координат скана.")
        alignment = align(scene, members, cloud, pivot)
        cloud = transform(members, cloud, alignment)
    rows = compare_model(scene, cloud)
    return cloud, rows, alignment, additions(scene, cloud, members, rows)
