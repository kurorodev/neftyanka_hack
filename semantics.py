"""Associate points with finite candidate surfaces. Distances and units in metres."""
import base64

import numpy as np

CLASSES = ("unassigned", "pipe", "bend", "beam", "column", "wall", "slab", "shell", "tee", "housing")
COLORS = np.array([[79, 101, 121], [255, 173, 82], [255, 98, 143], [101, 213, 252],
                   [197, 154, 255], [87, 199, 190], [120, 159, 206], [190, 228, 87], [70, 221, 193],
                   [110, 211, 255]], dtype=np.uint8)


def distance(points, o, basis):
    delta = points - o["center"]
    kind = o["type"]
    if kind == "tee":
        x,z = delta@o["branchDir"],delta@o["axis"]
        y = delta@np.cross(o["axis"],o["branchDir"])
        run = np.hypot(x,y)-o["radius"]
        side = np.hypot(y,z)-o["branchRadius"]
        # Exclude the two interior walls of the union.
        a = np.where((x>0)&(side<0),np.inf,np.hypot(run,np.maximum(0.,abs(z)-o["length"]/2)))
        b = np.where((x<0)|(run<0),np.inf,np.hypot(side,np.maximum(0.,x-o["branchLength"])))
        return np.minimum(a,b)
    if kind == "housing":
        from housing import distance as housing_distance
        return housing_distance(delta,o)
    if kind == "shell":
        z = delta @ o["axis"]
        u = delta @ o["startDir"]
        v = delta @ np.cross(o["axis"], o["startDir"])
        angle = np.arctan2(v, u) % (2*np.pi)
        # A cylinder with an unobserved back must never claim points on the back.
        on_arc = (angle <= o["sweep"]+1e-10) | (angle > 2*np.pi-1e-10)
        error = np.hypot(np.hypot(u, v)-o["radius"], np.maximum(0., abs(z)-o["length"]/2))
        return np.where(on_arc, error, np.inf)
    if kind == "pipe":
        z = delta @ o["axis"]
        radial = np.sqrt(np.maximum(0., np.einsum("ij,ij->i", delta, delta)-z*z))
        return np.hypot(abs(radial-o["radius"]), np.maximum(0., abs(z)-o["length"]/2))
    if kind == "bend":
        rel = points - o["bendOrigin"]
        u, v = o["startDir"], o["endDir"]
        x, y = rel @ u, rel @ v
        err = abs(np.hypot(np.hypot(x, y)-o["bendRadius"], rel @ np.cross(u, v))-o["radius"])
        return np.where((x >= 0) & (y >= 0), err, np.inf)
    if "disk" in o:
        local = delta @ o["basis"]
        radial = np.linalg.norm(local[:,:2]-o["disk"]["offset"],axis=1)
        return np.hypot(local[:,2],np.maximum(0.,radial-o["disk"]["radius"]))
    if "footprint" in o:
        from planar import footprint_mask
        fp = o["footprint"]
        axis = fp["axis"]
        order = [(axis+1)%3, (axis+2)%3]
        local = delta @ o["basis"]
        uv = local[:,order]/np.asarray(o["size"])[order]+.5
        inside = ((uv >= -1e-9) & (uv <= 1+1e-9)).all(axis=1)
        shape = np.array(fp["shape"])
        bins = np.clip(np.floor(uv*shape).astype(int), 0, shape-1)
        mask = footprint_mask(fp)
        hit = mask[tuple(bins.T)]
        if "offsetsMM" in fp:
            from plant_relief import interpolate
            index = np.cumsum(mask.ravel()).reshape(mask.shape)-1
            keep = inside & hit
            error = np.full(len(points),np.inf)
            offsets = np.asarray(fp["offsetsMM"])[index[tuple(bins[keep].T)]]
            h = interpolate(offsets*.001,uv[keep]*shape-bins[keep])
            error[keep] = abs(local[keep,axis]-h)
            return error
        return np.where(inside & hit, abs(local[:,axis]), np.inf)
    q = abs(delta @ o.get("basis", basis))
    w, h, length = np.asarray(o["size"])/2
    if kind in ("beam", "column"):
        x, y, z = q.T
        web = np.hypot(x, np.maximum(0., y-h))
        flange = np.hypot(y-h, np.maximum(0., x-w))
        return np.hypot(np.minimum(web, flange), np.maximum(0., z-length))
    return np.linalg.norm(np.maximum(0., q-[w, h, length]), axis=1)


def assign(points, objects, basis, tree=None, *, ifc_hits=None):
    from planar import is_panel
    ids = np.zeros(len(points), dtype="<u4")
    labels = np.zeros(len(points), dtype=np.uint8)
    best = np.full(len(points), np.inf)
    for o in objects:
        kind = o["type"]
        if kind not in CLASSES[1:]:
            continue
        tol = .012 if kind not in ("wall", "slab") else .02
        if kind in ("pipe", "bend"):
            tol = min(tol, .15*o["radius"])
        if kind == "shell":
            tol = .015
        if kind == "tee":
            tol = min(tol,.15*o["branchRadius"])
            extent = np.maximum(abs(np.asarray(o["axis"]))*o["length"]/2+o["radius"],
                                abs(np.asarray(o["branchDir"]))*o["branchLength"]+o["branchRadius"])
        elif kind == "housing":
            tol = .008
            radius = max(o["radius"],*(s or 0. for s in o["steps"]))
            extent = np.abs(o["axis"])*o["length"]/2 + radius
        elif kind in ("pipe", "shell"):
            extent = np.abs(o["axis"])*o["length"]/2 + o["radius"]
        elif "disk" in o:
            extent = np.abs(np.asarray(o["basis"])[:,:2]) @ (np.abs(o["disk"]["offset"])+o["disk"]["radius"])
        elif kind == "bend":
            extent = o["bendRadius"]+o["radius"]
        else:
            extent = np.abs(o.get("basis", basis)) @ np.asarray(o["size"])/2
        a, b = np.asarray(o["center"])-extent-tol, np.asarray(o["center"])+extent+tol
        nearby = None
        if tree is not None:
            nearby = np.asarray(tree.query_ball_point(o["center"], np.linalg.norm(b-a)/2+1e-9),dtype=int)
        x, y, z = (points if nearby is None else points[nearby]).T
        idx = np.flatnonzero((x>=a[0]) & (x<=b[0]) & (y>=a[1]) & (y<=b[1]) & (z>=a[2]) & (z<=b[2]))
        if nearby is not None:
            idx = nearby[idx]
        if not len(idx):
            continue
        error = distance(points[idx], o, basis)
        # A non-exported candidate can be closer. Count the union of IFC supports independently.
        if ifc_hits is not None and (kind not in ("wall","slab") or is_panel(o)):
            ifc_hits[idx[error<=tol]] = True
        keep = (error <= tol) & (error < best[idx])
        chosen = idx[keep]
        best[chosen] = error[keep]
        ids[chosen] = o["id"]
        labels[chosen] = CLASSES.index(kind)
    return ids, labels, best


def display_labels(labels):
    return dict(rgb=base64.b64encode(COLORS[labels].tobytes()).decode("ascii"),
                counts=dict(zip(CLASSES, np.bincount(labels, minlength=len(CLASSES)).tolist())))


def label_preview(scene):
    points = np.frombuffer(base64.b64decode(scene["points"]), dtype="<f4").reshape(-1, 3)
    _, labels, _ = assign(points, scene["objects"], scene["basis"])
    return display_labels(labels)


def write_ply(path, points, origin, labels, ids):
    from plyfile import PlyData, PlyElement
    values = np.empty(len(points), dtype=[("x","<f8"),("y","<f8"),("z","<f8"),
                       ("red","u1"),("green","u1"),("blue","u1"),("semantic","u1"),("object_id","<u4")])
    for k, axis in enumerate("xyz"):
        values[axis] = points[:,k]+origin[k]
    for k, color in enumerate(("red","green","blue")):
        values[color] = COLORS[labels, k]
    values["semantic"], values["object_id"] = labels, ids
    PlyData([PlyElement.describe(values, "vertex")], byte_order="<",
            comments=["XYZ project metres", "semantic: " + " ".join(CLASSES)]).write(str(path))
