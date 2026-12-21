"""Match imported CAD parts to measured candidates using CPU geometry only."""
from collections import Counter

import numpy as np

from cad_catalog import load_catalog
from cad_import import KINDS, feature_edges

MIN_POINTS = 30
MAX_POINTS = 600
CAD_COLUMNS = ["CAD статус", "CAD ID", "CAD деталь", "CAD источник",
               "CAD медиана, мм", "CAD P90, мм", "CAD доля в допуске"]


def csv_values(obj):
    cad = obj.get("cad", {})
    return [obj.get("catalogMatch", {}).get("status", ""), cad.get("id", ""),
            cad.get("name", ""), cad.get("source", ""),
            round(cad["median"] * 1000, 3) if cad else "",
            round(cad["p90"] * 1000, 3) if cad else "",
            round(cad["coverage"], 4) if cad else ""]


def placement(obj):
    """Same local axes and origin as the IFC exporter for supported objects."""
    if obj["type"] == "bend":
        axis = -np.asarray(obj["endDir"])
        ref = np.asarray(obj["startDir"])
        start = np.asarray(obj["bendOrigin"])
    else:
        axis = np.asarray(obj["axis"])
        start = np.asarray(obj["center"]) - axis * obj["length"] / 2
        if obj["type"] == "pipe":
            ref = np.cross(axis, [1, 0, 0] if abs(axis[0]) < .9 else [0, 1, 0])
            ref /= np.linalg.norm(ref)
        else:
            ref = np.asarray(obj["basis"])[:, 0]
    return start, np.column_stack((ref, np.cross(axis, ref), axis))


def dimension_error(obj, part):
    kind = obj["type"]
    compatible = part["kind"] == kind or {part["kind"], kind} == {"beam", "column"}
    if not compatible:
        return np.inf
    dims = part["dimensions"]
    if kind in ("pipe", "bend"):
        radius = obj["radius"]
        radius_error = abs(radius - dims["radius"])
        if radius_error > min(.006, max(.002, radius * .04)):
            return np.inf
        if kind == "bend" and abs(obj["bendRadius"] - dims["bendRadius"]) > .006:
            return np.inf
        return radius_error + (abs(obj["bendRadius"] - dims["bendRadius"]) if kind == "bend" else 0)
    width, spacing = obj["size"][:2]
    dw = abs(width - dims["width"])
    # The measured planes may follow the outer or middle face of a flange.
    dh = min(abs(spacing - dims["depth"]), abs(spacing - dims["spacing"]))
    return dw + dh if dw <= .01 and dh <= .01 else np.inf


def candidate_mesh(obj, part):
    vertices = np.array(part["vertices"], dtype=float)
    scale = 1.
    if obj["type"] != "bend":
        scale = obj["length"] / part["dimensions"]["length"]
        vertices[:, 2] *= scale
    return vertices, np.asarray(part["faces"], dtype=int), scale


def score_mesh(vertices, faces, points):
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    distances = np.concatenate([trimesh.proximity.closest_point(mesh, points[i:i+64])[1]
                                for i in range(0, len(points), 64)])
    return dict(median=float(np.median(distances)), p90=float(np.percentile(distances, 90)),
                coverage=float(np.mean(distances <= .012)), points=len(points))


def match_object(obj, parts, points):
    candidates = sorted(((dimension_error(obj, part), part["id"], part) for part in parts),
                        key=lambda candidate: candidate[:2])
    candidates = [part for error, _, part in candidates if np.isfinite(error)]
    if not candidates:
        return dict(status="no-size")
    if len(points) < MIN_POINTS:
        return dict(status="no-evidence")
    points = points[np.linspace(0, len(points)-1, min(len(points), MAX_POINTS), dtype=int)]
    start, basis = placement(obj)
    local = (points - start) @ basis
    matches = []
    for part in candidates[:12]:
        vertices, faces, scale = candidate_mesh(obj, part)
        score = score_mesh(vertices, faces, local)
        if score["median"] <= .006 and score["p90"] <= .012 and score["coverage"] >= .9:
            matches.append((score["median"] + .5 * score["p90"], part, score, vertices, faces, scale))
    if not matches:
        return dict(status="rejected")
    matches.sort(key=lambda result: result[0])
    _, part, score, vertices, faces, scale = matches[0]
    if len(matches) > 1 and matches[1][0] - matches[0][0] < .00075:
        return dict(status="ambiguous", alternatives=[dict(id=p["id"], name=p["name"], **s)
                    for value, p, s, *_ in matches if value - matches[0][0] < .00075])
    # More parts of the same dimensions than were checked also require review.
    if len(candidates) > 12:
        return dict(status="ambiguous", alternatives=[dict(id=p["id"], name=p["name"])
                    for p in candidates[:12]])
    if "edges" not in part:
        import trimesh
        part["edges"] = feature_edges(trimesh.Trimesh(vertices=part["vertices"], faces=part["faces"], process=False))
    obj["cad"] = dict(id=part["id"], name=part["name"], source=part["source"],
                      sourceHash=part["sourceHash"], guid=part.get("guid"), properties=part.get("properties", {}),
                      dimensions=part["dimensions"], axialScale=scale, **score,
                      vertices=(vertices @ basis.T + start).tolist(), faces=faces.tolist(), edges=part["edges"])
    if part.get("color") is not None:
        obj["cad"]["color"] = part["color"]
    return dict(status="matched", id=part["id"], name=part["name"], **score)


def apply_catalog(objects, points, ids, directory):
    parts = load_catalog(directory)
    if not parts:
        return dict(templates=0, matched=0, eligible=0, statuses={})
    try:
        import trimesh  # noqa: F401
        import rtree  # noqa: F401
    except ImportError as exc:
        raise ValueError("Установите requirements-cad.txt для работы с каталогом") from exc
    # Group the assigned observations once, including for multi-million-point tiles.
    order = np.argsort(ids, kind="stable")
    unique, starts, counts = np.unique(ids[order], return_index=True, return_counts=True)
    ranges = {int(i): (start, start+count) for i, start, count in zip(unique, starts, counts)}
    statuses = Counter()
    for obj in objects:
        if obj["type"] not in KINDS:
            continue
        obj.pop("cad", None)
        first, last = ranges.get(obj["id"], (0, 0))
        sample = order[first:last: max(1, (last-first+MAX_POINTS-1)//MAX_POINTS)]
        result = match_object(obj, parts, points[sample])
        obj["catalogMatch"] = result
        statuses[result["status"]] += 1
    return dict(templates=len(parts), matched=statuses["matched"], eligible=sum(statuses.values()),
                statuses=dict(statuses))
