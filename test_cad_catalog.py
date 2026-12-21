"""CAD integration checks with independent hollow profiles and the bundled scan."""
import base64
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from cad_catalog import import_file, load_catalog
from cad_matching import apply_catalog, match_object, placement

HAS_CAD = all(importlib.util.find_spec(name) for name in ("trimesh", "rtree", "ifcopenshell"))
ROOT = Path(__file__).resolve().parent


def pipe_object(radius=.17, length=2.):
    return dict(id=1, type="pipe", center=[2., 3., 4.], axis=[0., 0., 1.],
                radius=radius, length=length, method="geometry", support=600, residual=.001)


def write_pipe(path, radius=.17, wall=.008, millimetres=True, color=None):
    """Build a test IFC catalog source with a real hollow circle, in mm by default."""
    from ifc_export import build
    from ifcopenshell.util.unit import convert_file_length_units

    obj = pipe_object(radius, 1.)
    model = build(dict(name="CAD fixture", origin=[400., 500., 6.]), [obj])
    solid, = model.by_type("IfcExtrudedAreaSolid")
    solid.SweptArea = model.create_entity("IfcCircleHollowProfileDef", ProfileType="AREA",
                                          Radius=radius, WallThickness=wall)
    element, = model.by_type("IfcPipeSegment")
    element.Name = "Hollow test pipe"
    if color is not None:
        shade, = model.by_type("IfcSurfaceStyleShading")
        shade.SurfaceColour.Red, shade.SurfaceColour.Green, shade.SurfaceColour.Blue = color
    if millimetres:
        model = convert_file_length_units(model, "MILLIMETER")
    model.write(str(path))


def pipe_points(obj):
    angle, height = np.meshgrid(np.linspace(0, 5., 60), np.linspace(.05, obj["length"]-.05, 20))
    points = np.column_stack((obj["radius"]*np.cos(angle.ravel()),
                              obj["radius"]*np.sin(angle.ravel()), height.ravel()))
    start, basis = placement(obj)
    return points @ basis.T + start


@unittest.skipUnless(HAS_CAD, "Install requirements-cad.txt and requirements-ifc.txt")
class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = self.root / "library"

    def test_ifc_hollow_mm_and_export(self):
        import ifcopenshell
        from ifc_export import export

        source = self.root / "part.ifc"
        write_pipe(source, color=(.64,.36,.22))
        first = import_file(source, self.library)
        self.assertEqual(first["total"], 1)
        self.assertEqual(import_file(source, self.library)["total"], 1)
        part, = load_catalog(self.library)
        self.assertAlmostEqual(part["dimensions"]["radius"], .17, delta=.0005)
        self.assertAlmostEqual(part["dimensions"]["length"], 1., places=6)
        self.assertAlmostEqual(part["dimensions"]["wallThickness"], .008, delta=.0005)
        np.testing.assert_allclose(part["color"], [.64,.36,.22])
        self.assertTrue(part["edges"])
        obj = pipe_object()
        points = pipe_points(obj)
        result = apply_catalog([obj], points, np.ones(len(points), dtype=int), self.library)
        self.assertEqual(result["matched"], 1)
        self.assertEqual(obj["method"], "geometry")
        self.assertAlmostEqual(obj["cad"]["axialScale"], 2.)
        np.testing.assert_allclose(obj["cad"]["color"], [.64,.36,.22])
        self.assertTrue(obj["cad"]["edges"])
        target = self.root / "model.ifc"
        export(dict(name="run", units="m", origin=[400., 500., 6.], objects=[obj]), target)
        model = ifcopenshell.open(str(target))
        mesh, = model.by_type("IfcTriangulatedFaceSet")
        coords = np.array(mesh.Coordinates.CoordList)
        radii = np.linalg.norm(coords[:, :2], axis=1)
        self.assertTrue(mesh.Closed)
        self.assertAlmostEqual(radii.min(), .162, delta=.0005)
        self.assertAlmostEqual(radii.max(), .17, delta=.0005)
        np.testing.assert_allclose([coords[:, 2].min(), coords[:, 2].max()], [0., 2.], atol=1e-8)
        self.assertEqual(len(model.by_type("IfcPipeSegment")), 1)
        shade, = model.by_type("IfcSurfaceStyleShading")
        rgb = shade.SurfaceColour
        np.testing.assert_allclose([rgb.Red,rgb.Green,rgb.Blue], [.64,.36,.22])

    def test_ambiguous_wall_thickness_and_rejected_geometry(self):
        for i, thickness in enumerate((.006, .012)):
            source = self.root / f"part-{i}.ifc"
            write_pipe(source, wall=thickness)
            import_file(source, self.library)
        parts = load_catalog(self.library)
        obj = pipe_object()
        result = match_object(obj, parts, pipe_points(obj))
        self.assertEqual(result["status"], "ambiguous")
        self.assertNotIn("cad", obj)
        self.assertEqual(len(result["alternatives"]), 2)
        self.assertEqual(match_object(pipe_object(.25), parts, pipe_points(obj))["status"], "no-size")
        self.assertEqual(match_object(obj, parts, pipe_points(obj)[:10])["status"], "no-evidence")
        self.assertEqual(match_object(obj, parts, pipe_points(obj) + [2., 0., 0.])["status"], "rejected")

    def test_ifc_bend_and_steel(self):
        import ifcopenshell
        source = ROOT / "Sample-workshop.ifc"
        model = ifcopenshell.open(str(source))
        bend = model.by_type("IfcPipeFitting")[0]
        beam = model.by_type("IfcBeam")[0]
        for element in (bend, beam):
            import_file(source, self.library, guid=element.GlobalId)
        parts = load_catalog(self.library)
        b = next(p for p in parts if p["kind"] == "bend")["dimensions"]
        obj = dict(type="bend", startDir=[1., 0., 0.], endDir=[0., 1., 0.],
                   bendOrigin=[1., 2., 3.], **b)
        a, t = np.meshgrid(np.linspace(0, 5., 40), np.linspace(.05, 1.52, 30))
        r = b["bendRadius"]+b["radius"]*np.cos(a)
        local = np.column_stack(((r*np.cos(t)).ravel(), (b["radius"]*np.sin(a)).ravel(), (-r*np.sin(t)).ravel()))
        start, basis = placement(obj)
        self.assertEqual(match_object(obj, parts, local @ basis.T + start)["status"], "matched")
        s = next(p for p in parts if p["kind"] == "beam")["dimensions"]
        steel = dict(type="column", size=[s["width"], s["spacing"], 3.], length=3.,
                     axis=[0., 0., 1.], basis=np.eye(3), center=[1., 2., 3.])
        x, z = np.meshgrid(np.linspace(-s["width"]/2, s["width"]/2, 20), np.linspace(.1, 2.9, 20))
        local = np.column_stack((x.ravel(), np.full(x.size, s["depth"]/2), z.ravel()))
        start, basis = placement(steel)
        self.assertEqual(match_object(steel, parts, local @ basis.T + start)["status"], "matched")

    @unittest.skipUnless(importlib.util.find_spec("cadquery"), "Install requirements-step.txt")
    def test_step_hollow_and_axis(self):
        import cadquery as cq
        source = self.root / "tube.step"
        tube = cq.Workplane("XY").circle(100).circle(94).extrude(1000).rotate((0,0,0),(0,1,0),90)
        cq.Assembly().add(tube, name="tube", color=cq.Color(.28,.48,.66)).export(str(source))
        import_file(source, self.library, kind="pipe", axis="x")
        part, = load_catalog(self.library)
        self.assertAlmostEqual(part["dimensions"]["radius"], .1, delta=.0005)
        np.testing.assert_allclose(part["color"], [.28,.48,.66], atol=.015)
        self.assertAlmostEqual(part["dimensions"]["length"], 1., places=6)
        obj = pipe_object(.1)
        self.assertEqual(match_object(obj, [part], pipe_points(obj))["status"], "matched")
        bad = self.root / "taper.step"
        cq.Workplane("XY").circle(100).workplane(offset=1000).circle(75).loft().export(str(bad))
        with self.assertRaises(ValueError):
            import_file(bad, self.library, kind="pipe")

    def test_builtin_demo(self):
        from cloud_import import process
        events = {}
        process(io.BytesIO(), 0, "workshop", "m", lambda stage, **msg: events.update({stage: msg}), self.library)
        scene = events["done"]["scene"]
        self.assertEqual(scene["catalog"]["templates"], 8)
        self.assertEqual(scene["catalog"]["matched"], 18)
        self.assertFalse(self.library.exists())
        matched = [o for o in scene["objects"] if "cad" in o]
        self.assertTrue(all(o["cad"]["source"] == "Sample-catalog.ifc" for o in matched))

    def test_workshop_import(self):
        from cloud_import import process
        source = self.root / "pipe.ifc"
        write_pipe(source)
        import_file(source, self.library)
        events = {}
        process(io.BytesIO(), 0, "workshop", "m", lambda stage, **msg: events.update({stage: msg}), self.library)
        scene = events["done"]["scene"]
        self.assertGreaterEqual(scene["catalog"]["matched"], 2)
        self.assertTrue(scene["neural"])
        self.assertIn("catalog", events)
        with ZipFile(io.BytesIO(base64.b64decode(events["done"]["archive"]))) as archive:
            self.assertIsNone(archive.testzip())
            data = json.loads(archive.read("result.json"))
            self.assertEqual(data["catalog"]["matched"], scene["catalog"]["matched"])
            self.assertIn("CAD статус", archive.read("result.csv").decode("utf-8-sig"))
            self.assertIn(b"IFCTRIANGULATEDFACESET", archive.read("result.ifc"))


if __name__ == "__main__":
    unittest.main()
