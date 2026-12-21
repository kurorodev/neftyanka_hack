"""Convert engineering CAD parts into metre-based, placement-independent meshes."""
from pathlib import Path

import numpy as np

KINDS = ("pipe", "beam", "column", "bend")
AXES = {"z": (0, 1, 2), "x": (1, 2, 0), "y": (2, 0, 1)}
MAX_FACES = 100000


def feature_edges(mesh):
    return mesh.face_adjacency_edges[mesh.face_adjacency_angles > np.deg2rad(28)].tolist()


def ifc_color(geometry, vertices, faces):
    # Apply only a style explicitly provided by the source, not IFC engine defaults.
    ids = np.asarray(geometry.material_ids, dtype=int)
    valid = (ids >= 0) & (ids < len(geometry.materials))
    if len(ids) != len(faces) or not valid.any():
        return None
    triangles = vertices[faces[valid]]
    areas = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                    triangles[:, 2]-triangles[:, 0]), axis=1)
    index = np.bincount(ids[valid], weights=areas).argmax()
    rgb = geometry.materials[index].get_color()
    color = [rgb.r(), rgb.g(), rgb.b()]
    return color if all(np.isfinite(color)) and all(0 <= v <= 1 for v in color) else None


def step_color(cq, path):
    # STEPCAF preserves the XCAF presentation style of an individual part.
    try:
        assembly = cq.Assembly.load(str(path), importType="STEP")
        for _, node in assembly.traverse():
            if node.color is not None and node.shapes:
                return list(node.color.toTuple()[:3])
        if assembly.color is not None:
            return list(assembly.color.toTuple()[:3])
    except (RuntimeError, ValueError, OSError):
        pass
    return None


def prepare_mesh(vertices, faces, kind, axis="z"):
    """Accept straight, constant-section solids and canonical quarter-turn elbows."""
    import trimesh

    if kind not in KINDS or axis not in AXES:
        raise ValueError("Неизвестный тип детали или ось")
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or len(faces) > MAX_FACES or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Нужна корректная сетка детали до 100 000 треугольников")
    mesh = trimesh.Trimesh(vertices=vertices[:, AXES[axis]], faces=faces, process=True, validate=True)
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError("Нужно замкнутое объёмное CAD-тело")
    vertices = np.array(mesh.vertices, copy=True)
    lo, hi = vertices.min(0), vertices.max(0)
    width, depth, length = hi - lo
    if min(width, depth, length) < 0.001 or max(width, depth, length) > 250:
        raise ValueError("Проверьте размер и единицы CAD-детали")

    if kind == "bend":
        if axis != "z":
            raise ValueError("Для отвода нужна каноническая ориентация XZ")
        # A quarter of a torus, with ports at (+R, 0, 0) and (0, 0, -R).
        vertices -= [lo[0], (lo[1] + hi[1]) / 2, hi[2]]
        radius = depth / 2
        turn = (width + length) / 2 - radius
        error = np.hypot(np.hypot(vertices[:, 0], vertices[:, 2]) - turn, vertices[:, 1])
        tol = max(.0005, radius * .005)
        if (turn <= radius or abs(width - length) > 2 * tol
                or np.max(error) > radius + tol or np.max(error) < radius - tol):
            raise ValueError("Ожидается круглый отвод 90° в плоскости XZ, без патрубков")
        dims = dict(radius=float(radius), bendRadius=float(turn), length=float(turn * np.pi / 2))
    else:
        vertices -= [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
        # Only resize proven prisms. A flange, tapered pipe or intermediate hole
        # must never be stretched into a different engineering component.
        ends = vertices[:, 2] > length / 2
        tol = max(1e-6, length * 1e-7)
        if np.max(np.abs(vertices[:, 2] - ends * length)) > tol:
            raise ValueError("Для переменной длины требуется прямой профиль постоянного сечения")
        vertices[:, 2] = ends * length
        side = vertices[mesh.faces]
        edges = np.roll(side, -1, axis=1) - side
        crosses = np.ptp(side[:, :, 2], axis=1) > tol
        longitudinal = (np.linalg.norm(edges[:, :, :2], axis=2) < .0001) & (abs(edges[:, :, 2]) > tol)
        if np.any(crosses & ~longitudinal.any(1)):
            raise ValueError("Боковая поверхность не является прямой экструзией")
        from scipy.spatial import cKDTree
        a, b = vertices[~ends, :2], vertices[ends, :2]
        if (not len(a) or not len(b)
                or max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()) > .0001):
            raise ValueError("Сечения на торцах CAD-детали различаются")
        if kind == "pipe":
            radial = np.linalg.norm(vertices[:, :2], axis=1)
            radius = float(radial.max())
            ring = np.unique(np.round(vertices[abs(radial - radius) < .0005, :2], 6), axis=0)
            if abs(width - depth) > .001 or len(ring) < 12:
                raise ValueError("Ожидается прямой круглый профиль трубы")
            dims = dict(radius=radius, length=float(length))
            inner = float(radial.min())
            if (mesh.euler_number == 0 and inner > 0 and radius-inner > 1e-5
                    and np.all(np.minimum(abs(radial-radius), abs(radial-inner)) < .0005)):
                dims["wallThickness"] = radius-inner
        else:
            x, y = abs(vertices[:, 0]), abs(vertices[:, 1])
            inside = y[y < depth / 2 - 1e-5]
            if not len(inside) or x.min() >= width / 2 - .0001:
                raise ValueError("Ожидается двутавровый профиль, ширина полки вдоль X")
            dims = dict(width=float(width), depth=float(depth),
                        spacing=float(depth / 2 + inside.max()), length=float(length))
            if mesh.volume / (width * depth * length) > .85:
                raise ValueError("Сечение похоже на сплошной прямоугольный профиль")
    return dict(kind=kind, dimensions=dims, vertices=vertices.tolist(), faces=mesh.faces.tolist(),
                edges=feature_edges(mesh))


def element_kind(element):
    for name, kind in (("IfcPipeSegment", "pipe"), ("IfcBeam", "beam"), ("IfcColumn", "column")):
        if element.is_a(name):
            return kind
    if element.is_a("IfcPipeFitting"):
        from ifcopenshell.util.element import get_predefined_type
        if get_predefined_type(element) == "BEND":
            return "bend"
    return None


def source_properties(element):
    from ifcopenshell.util.element import get_psets
    selected = {}
    for name, values in get_psets(element).items():
        if name in ("Pset_ManufacturerTypeInformation", "Pset_ManufacturerOccurrence"):
            for key, value in values.items():
                if key != "id" and isinstance(value, (str, int, float, bool)):
                    selected[key] = str(value)[:500]
    return selected


def read_ifc(path, kind=None, axis="z", guid=None):
    import ifcopenshell
    import ifcopenshell.geom

    model = ifcopenshell.open(str(path))
    if guid:
        try:
            element = model.by_guid(guid)
        except RuntimeError as exc:
            raise ValueError("Указанный IFC GlobalId не найден") from exc
        if element is None or not element.is_a("IfcElement") or not element.Representation:
            raise ValueError("GlobalId должен указывать на IFC-элемент с геометрией")
        elements = [element]
    else:
        elements = [element for element in model.by_type("IfcElement") if element.Representation]
    if kind and len(elements) != 1:
        raise ValueError("Для явного типа выберите один IFC-элемент по GlobalId")
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", False)
    settings.set("weld-vertices", True)
    settings.set("apply-default-materials", False)
    settings.set("mesher-linear-deflection", .0001)
    result, skipped = [], []
    for element in elements:
        name = element.Name or element.is_a()
        category = kind or element_kind(element)
        if category is None:
            skipped.append(f"{name}: тип пока не поддерживается")
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, element)
            vertices = np.asarray(shape.geometry.verts).reshape(-1, 3)
            faces = np.asarray(shape.geometry.faces).reshape(-1, 3)
            part = prepare_mesh(vertices, faces, category, axis)
            part.update(name=name, guid=element.GlobalId, properties=source_properties(element))
            color = ifc_color(shape.geometry, vertices, faces)
            if color is not None:
                part["color"] = color
            result.append(part)
        except (RuntimeError, ValueError) as exc:
            skipped.append(f"{name}: {exc}")
    return result, skipped


def read_step(path, kind, axis):
    if not kind:
        raise ValueError("Для STEP выберите тип детали")
    try:
        import cadquery as cq
    except ImportError as exc:
        raise ValueError("Для STEP установите requirements-step.txt") from exc
    shapes = cq.importers.importStep(str(path)).solids().vals()
    if len(shapes) != 1:
        raise ValueError("Экспортируйте одну объёмную CAD-деталь в STEP")
    # OpenCASCADE imports STEP into millimetres. Keep the tessellation tolerance
    # at 0.1 mm, then convert coordinates to the project's metre convention.
    vertices, faces = shapes[0].tessellate(.1, .1)
    part = prepare_mesh(np.array([v.toTuple() for v in vertices]) * .001, faces, kind, axis)
    part.update(name=Path(path).stem, properties={})
    color = step_color(cq, path)
    if color is not None:
        part["color"] = color
    return [part], []
