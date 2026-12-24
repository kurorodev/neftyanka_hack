"""Reconstruct registered XYZ or the project block and export measured BIM candidates."""
import argparse
from itertools import chain
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
KINDS = {"pipe", "beam", "column", "shell"}


def read_xyz(path, units):
    # Keep double precision until the project origin is subtracted.
    points = np.loadtxt(path, comments="#", usecols=(0, 1, 2), ndmin=2)
    if len(points) < 100 or not np.isfinite(points).all():
        raise ValueError("Нужно не менее 100 конечных точек XYZ")
    if units == "mm":
        points *= .001
    if np.max(np.ptp(points, axis=0)) > 250:
        raise ValueError("Проверьте единицы или выделите участок размером до 250 м")
    origin = np.round(np.median(points, axis=0))
    return points - origin, origin


def from_xyz(path, units):
    points, origin = read_xyz(path, units)
    return reconstruct_local(path.stem, points, origin)


def competing_sections(objects,evidence):
    """Reject internally tangent fits that reuse a stronger pipe along the same span."""
    pipes = sorted((o for o in objects if o["type"]=="pipe"),key=lambda o:-o["support"])
    kept = []
    rejected = set()
    for o in pipes:
        section,cross = evidence[id(o)]
        for p in kept:
            if p["support"]<2*o["support"]:
                break
            if abs(p["axis"]@o["axis"])<.99999 or p["residual"]>=o["residual"]:
                continue
            delta = p["center"]-o["center"]
            # Compare sections only if the stronger run covers nearly all of this one.
            if abs(delta@o["axis"])+.45*o["length"]>p["length"]/2:
                continue
            gap = abs(p["radius"]-o["radius"])
            if gap<.015 or abs(np.linalg.norm(delta@cross)-gap)>.01:
                continue
            error = abs(np.linalg.norm(section-p["center"]@cross,axis=1)-p["radius"])
            if (error<=.008).mean()>=.75 and np.median(error)<.8*o["residual"]:
                rejected.add(id(o))
                break
        if id(o) not in rejected:
            kept.append(o)
    return [o for o in objects if id(o) not in rejected]


def reconstruct_local(name, points, origin, planes=False, estimate_up=False, vote_budget=60000, flange_seeds=None, *, use_model=True):
    from assembly import narrow_faces, combine
    from columns import trace_columns
    from geometry import frame, pipes
    from profiles import profiles, paired_profiles, overlaps_profile, explained_by_steel
    from scipy.spatial import cKDTree
    sample = points
    if len(points) > 400000:
        sample = np.random.default_rng(42).choice(points, 400000, replace=False)
    if estimate_up:
        # Fit in the measured building frame. Geometry routines map their
        # results back to scanner coordinates using the columns of basis.
        from registration import canonical
        basis, world_normals = canonical(sample)
        xyz, normals = sample @ basis, world_normals @ basis
    else:
        xyz, normals, basis = frame(sample)
    faces = list(narrow_faces(xyz, normals, basis, flange_seeds))
    fitted, objects, paired, evidence = [], [], [], {}
    rng = np.random.default_rng(42)
    model = None
    if use_model:
        from generator import load_model, WEIGHTS, refine
        model = load_model() if WEIGHTS.is_file() else None
    for axis in range(3):
        initial = pipes(xyz, normals, axis, basis, rng, budget=vote_budget)
        extra = pipes(xyz, normals, axis, basis, rng, dense=True)
        for obj in chain(initial, extra):
            section, cross = obj.pop("section"), obj.pop("basis")
            obj["method"] = "geometry"
            if model is not None:
                refine(model, obj, section, cross)
            evidence[id(obj)] = (section, cross)
            objects.append(obj)
        if faces:
            tree = cKDTree(np.delete(xyz, axis, 1))
            fitted.extend(profiles(faces, basis, xyz, tree, axis))
            paired.extend(paired_profiles(faces, basis, xyz, tree, axis))
    if planes:
        from geometry import surfaces
        for axis in range(3):
            objects.extend(dict(o, basis=basis, method="geometry") for o in surfaces(xyz, normals, axis, basis, capture=True))
    from shells import horizontal_shells, shells
    patches = list(chain(shells(xyz, normals, basis), horizontal_shells(xyz, normals, basis)))
    if planes:
        from planar import trace_planes
        from semantics import distance
        # A tangent strip on a large cylinder can pass the plane detector.
        # Only suppress it if the measured arc fits almost all of its actual returns better.
        def tangent(o):
            if "_patch" not in o or not patches:
                return False
            support = o["_patch"] @ basis.T
            for patch in patches:
                err = distance(support,patch,basis)
                if (err<=.015).mean()>=.95 and np.median(err)<.5*o["residual"]:
                    return True
            return False
        objects = [o for o in objects if not tangent(o)]
    objects = combine(competing_sections(objects,evidence) + faces)
    if planes:
        trace_planes(objects)
    for face, profile in fitted:
        if "id" in face:
            profile.update(id=len(objects) + 1, sourceFaceId=face["id"])
            objects.append(profile)
    steel = [o for o in objects if o["type"] in ("beam", "column")]
    for left, right, profile in paired:
        if "id" not in left or "id" not in right or overlaps_profile(profile, steel):
            continue
        profile.update(id=len(objects)+1, flangeFaceIds=[left["id"], right["id"]])
        objects.append(profile)
        steel.append(profile)
    trace_columns(objects, points)
    from steel_ends import refine_steel
    refine_steel(objects, points)
    objects = [o for o in objects if o["type"] != "pipe" or
               not explained_by_steel(o, *evidence[id(o)], steel)]
    next_id = max((o["id"] for o in objects), default=0)+1
    for i, item in enumerate(patches, next_id):
        objects.append(dict(item, id=i))
    return dict(name=name, origin=origin, units="m", basis=basis, sampled=len(points),
                detectionPoints=len(sample), neural=model is not None, objects=objects), points


def local_data(scene):
    result = {k: v for k, v in scene.items() if k not in ("points", "surface", "voxels", "objects")}
    result["objects"] = [o for o in scene["objects"] if o["type"] in KINDS]
    result["status"] = "unverified candidates"
    return json.loads(json.dumps(result, default=lambda a: a.tolist(), allow_nan=False))


def scene_config(data, points, ifc_path, labels=None, previews=None, patches=None, preview_limit=250000):
    import base64
    def encoded(raw):
        return base64.b64encode(raw).decode("ascii")
    # Use a fixed scene key. A user-supplied filename is only displayed as text.
    scene = dict(data, raw=True, name="xyz", stations=[data["name"]], records=len(points),
                 points=encoded(np.ascontiguousarray(points[::max(1, (len(points)+preview_limit-1)//preview_limit)], dtype="<f4")))
    if labels is not None:
        from semantics import display_labels
        scene["semantic"] = display_labels(labels[::max(1, (len(points)+preview_limit-1)//preview_limit)])
    if patches:
        scene["patches"] = patches
    config = dict(stations={}, scenes={"xyz": scene}, ifc={})
    if ifc_path:
        config["ifc"]["xyz"] = encoded(ifc_path.read_bytes())
    if previews:
        config["alignment"] = previews
    return config


def main():
    from scan_support import coverage, remote
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--xyz", type=Path)
    source.add_argument("--building", action="store_true", help="S095 from RCP and ZIPs")
    parser.add_argument("--units", choices=("m", "mm"), default="m")
    parser.add_argument("--out", type=Path, required=True, help="Output base name without extension")
    parser.add_argument("--no-bends", action="store_true", help="Keep original straight segments")
    parser.add_argument("--ssh")
    parser.add_argument("--expected-name")
    parser.add_argument("--identity", type=Path, default=Path.home()/".ssh"/"id_ed25519")
    parser.add_argument("--ifc-python", type=Path)
    parser.add_argument("--catalog", type=Path, help="Local CAD library directory")
    parser.add_argument("--json-only", action="store_true")
    args = parser.parse_args()
    if args.ssh and not args.expected_name:
        parser.error("--ssh requires --expected-name")
    if args.building:
        import app
        scene = app.generate("building", with_bends=False)
        points = app.building_geometry()[0]
    else:
        scene, points = from_xyz(args.xyz, args.units)
    data = local_data(scene)
    objects = data["objects"]
    if not objects:
        parser.error("В выборке не найдено труб, двутавров или цилиндрических поверхностей")
    points = np.asarray(points, dtype="f4", order="C")
    if not args.no_bends:
        from bends import connect
        connect(objects, points)
        data = json.loads(json.dumps(data, default=lambda a: a.tolist(), allow_nan=False))
        objects = data["objects"]
    print(len(points), "points,", len(objects), "objects", flush=True)
    straight = [o for o in objects if o["type"] not in ("bend", "shell")]
    check = (remote(points, straight, args.ssh, args.identity, args.expected_name)
             if args.ssh else coverage(points, straight))
    for obj, record in zip(straight, check, strict=True):
        obj["scanCheck"] = {k: v for k, v in record.items() if k != "id"}
    if args.catalog is not None:
        from semantics import assign
        from cad_matching import apply_catalog
        ids, _, _ = assign(points, objects, data["basis"])
        data["catalog"] = apply_catalog(objects, points, ids, args.catalog)
    out = Path(str(args.out) + ".json")
    out.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(out, flush=True)
    if not args.json_only:
        exe = args.ifc_python or sys.executable
        ifc_path = Path(str(args.out) + ".ifc")
        subprocess.run([exe, ROOT/"ifc_export.py", out, ifc_path], check=True)


if __name__ == "__main__":
    main()
