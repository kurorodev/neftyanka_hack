"""Drawing-guided cross-section fitting. Geometry in metres, reported shifts in mm."""
import numpy as np
from scipy.optimize import least_squares


def fit_pipe(o, cloud, *, support=False):
    axis = np.array(o["axis"])
    side = np.cross([0, 0, 1] if abs(axis[2]) < .9 else [1, 0, 0], axis)
    side /= np.linalg.norm(side)
    up = np.cross(axis, side)
    delta = cloud-o["center"]
    along = delta@axis
    section = np.column_stack([delta@side, delta@up])
    r = o["radius"]
    zone = (abs(along) < o["length"]*.48) & (abs(np.linalg.norm(section, axis=1)-r) < min(.15, r*.8))
    points = section[zone]
    row = dict(id=o["id"], count=len(points), valid=False)
    if len(points) < 40:
        return row
    def residual(offset):
        return np.linalg.norm(points-offset, axis=1)-r
    fit = least_squares(residual, [0., 0.], loss="soft_l1", f_scale=.004, max_nfev=40)
    good = abs(fit.fun) < .01
    if not fit.success or good.sum() < max(40, len(points)*.6):
        return row
    u, v = (points[good]-fit.x).T
    sectors = np.floor((np.arctan2(v, u)+np.pi)*6/np.pi).astype(int) % 12
    bins = np.floor((along[zone][good]/o["length"]+.5)*10)
    if len(set(sectors)) < 6 or len(set(bins)) < 6 or np.linalg.norm(fit.x) > min(.15, .8*r):
        return row
    if support:
        row["indices"] = np.flatnonzero(zone)[good]
    shift = (side*fit.x[0]+up*fit.x[1])*1000
    row.update(valid=True, shift=shift.tolist(), mm=float(np.linalg.norm(shift)),
               count=int(good.sum()), residual=float(np.median(abs(fit.fun[good]))*1000))
    return row


def paired_center(values, half):
    """Vote for a translation supported by both opposite faces, reject competing peaks."""
    grid = np.arange(-100, 101)
    sides = []
    for sign in (-1, 1):
        votes = np.rint((values-sign*half)*1000).astype(int)
        counts = np.bincount(votes[abs(votes) <= 103]+103, minlength=207)
        sides.append(np.convolve(counts, np.ones(7), mode="valid"))
    score = np.minimum(*sides)
    peak = grid[score.argmax()]
    if score.max() < 12 or score[abs(grid-peak) > 10].max() >= .75*score.max():
        return None
    offsets = []
    for sign in (-1, 1):
        d = values-sign*half
        offsets.append(np.median(d[abs(d-peak/1000) <= .004]))
    return float(np.mean(offsets))


def fit_steel(o, cloud, *, support=False):
    """Fit the two web faces and outer flange faces of the same I-section as the IFC."""
    basis = np.asarray(o["basis"])
    width, spacing, length = o["size"]
    flange_t = o.get("flange",.010)
    web_half = o.get("web",.010)/2
    half = (spacing+flange_t)/2
    x, y, z = ((cloud-o["center"])@basis).T
    zone = (abs(z) < length*.46) & (abs(x) < width/2+.11) & (abs(y) < half+.11)
    x, y, z = x[zone], y[zone], z[zone]
    row = dict(id=o["id"], valid=False, count=len(z))
    if len(z) < 60 or min(width, spacing) < .04:
        return row
    dy = paired_center(y, half)
    if dy is None:
        return row
    y = y-dy
    web = abs(y) < half-flange_t-.002
    dx = paired_center(x[web], web_half)
    if dx is None or np.hypot(dx, dy) > .10:
        return row
    x = x-dx
    bins = np.floor((z/length+.5)*10)
    hits = np.zeros(len(x), dtype=bool)
    for sign in (-1, 1):
        flange = (abs(y-sign*half) < .005) & (abs(x) <= width/2+.004)
        face = (abs(x-sign*web_half) < .005) & web
        for match, lateral, span in [(flange, x, width), (face, y, spacing)]:
            if (match.sum() < 12 or len(np.unique(bins[match])) < 5
                    or np.ptp(lateral[match]) < .4*span):
                return row
            hits |= match
    if hits.sum() < max(60, .40*len(z)):
        return row
    errors = np.where(web, abs(abs(x)-web_half), abs(abs(y)-half))
    if support:
        row["indices"] = np.flatnonzero(zone)[hits]
    shift = basis[:, :2] @ [dx, dy] * 1000
    row.update(valid=True, count=int(hits.sum()), shift=shift.tolist(),
               mm=float(np.linalg.norm(shift)), residual=float(np.median(errors[hits])*1000))
    return row


def compare_model(scene, cloud):
    """Check only supported parametric sections. Never translate a whole assembly implicitly."""
    from scipy.spatial import cKDTree
    if (cloud.ndim != 2 or cloud.shape[1] != 3 or not 30 <= len(cloud) <= 400000
            or not np.isfinite(cloud).all()):
        raise ValueError("Для сверки нужно от 30 до 400 000 точек XYZ в метрах.")
    tree = cKDTree(cloud)
    rows = []
    owners = np.full(len(cloud), -1, dtype=int)
    ambiguous = set()
    budget = 30000000
    for o in scene["objects"]:
        if o["type"] not in ("pipe", "column", "beam"):
            continue
        pipe = o["type"] == "pipe"
        radius = o["radius"] if pipe else np.hypot(*o["size"][:2])/2
        # A chain of spheres bounds the search around a long axis without scanning the entire site.
        n = min(256, max(1, int(np.ceil(o["length"]/max(1., 2*radius)))))
        t = ((np.arange(n)+.5)/n-.5)*o["length"]
        centers = np.asarray(o["center"]) + t[:, None]*o["axis"]
        reach = np.hypot(o["length"]/(2*n), radius+.16)
        counts = tree.query_ball_point(centers, reach, return_length=True)
        budget -= int(counts.sum())
        if budget < 0:
            raise ValueError("Слишком плотная сцена. Выберите меньший участок для сверки.")
        indices = np.unique(np.concatenate(tree.query_ball_point(centers, reach))).astype(int)
        row = (fit_pipe if pipe else fit_steel)(o, cloud[indices], support=True)
        if row["valid"]:
            # Do not let a single observed section move two competing design members.
            support = indices[row.pop("indices")]
            previous, overlap = np.unique(owners[support], return_counts=True)
            for i, count in zip(previous, overlap):
                if i >= 0 and count*2 > min(rows[i]["count"], len(support)):
                    ambiguous.update((i, len(rows)))
            owners[support] = len(rows)
        rows.append(dict(row, kind=o["type"]))
    for i in ambiguous:
        row = rows[i]
        rows[i] = dict(id=row["id"], kind=row["kind"], count=row["count"],
                       valid=False, reason="shared-points")
    if not rows:
        raise ValueError("Назначьте на чертеже трубы, балки или колонны.")
    return rows


def sample_frame(scene):
    """Synthetic web and flange returns for the built-in DXF, independent of user edits."""
    rng = np.random.default_rng(42)
    points = []
    shifted = set()
    for o in scene["objects"]:
        kind = o["type"]
        if kind not in ("beam", "column"):
            continue
        w, spacing, length = o["size"]
        # The first beam and column are deliberately out of tolerance.
        dx, dy = (0., .004)
        if kind not in shifted:
            dx, dy = (.032, 0.) if kind == "column" else (0., -.045)
            shifted.add(kind)
        u = rng.uniform(-.48, .48, 96)
        z = rng.uniform(-.44, .44, len(u))*length
        for sign in (-1, 1):
            for x, y in [(u*w, sign*(spacing+.01)/2), (sign*.005, u*(spacing-.02))]:
                local = np.stack(np.broadcast_arrays(x+dx, y+dy, z), axis=1)
                points.append(local@np.asarray(o["basis"]).T+o["center"]+rng.normal(0, .0008, local.shape))
    return np.vstack(points)
