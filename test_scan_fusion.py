import io
import json
import unittest
from zipfile import ZipFile

import ifcopenshell
import numpy as np

from scan_fusion import compare_model, fit_pipe, sample_frame
import track2
from test_track2 import plan


class FusionTests(unittest.TestCase):
    def test_platform(self):
        scene = track2.model(track2.drawing((track2.UI.parent / "drawings/KU02.dxf").read_bytes()))
        points = np.loadtxt(io.BytesIO(track2.fusion_example()))
        rows = compare_model(scene, points)
        self.assertEqual(len(rows), 86)
        self.assertTrue(all(r["valid"] for r in rows))
        self.assertEqual(sorted(round(r["mm"]) for r in rows if r["mm"] > 20), [32, 38, 42, 45, 65])

    def test_vertical_and_sloping(self):
        for axis in [[0., 0., 1.], [0., .8, .6]]:
            z = np.array(axis)
            x = np.array([1., 0., 0.])
            y = np.cross(z, x)
            t, a = np.meshgrid(np.linspace(-1.9, 1.9, 24), np.arange(20)*np.pi/10)
            cloud = (t.ravel()[:, None]*z + (.12*np.cos(a.ravel())+.03)[:, None]*x
                     + .12*np.sin(a.ravel())[:, None]*y)
            o = dict(id=1, axis=axis, length=4, center=[0, 0, 0], radius=.12)
            np.testing.assert_allclose(fit_pipe(o, cloud)["shift"], [30, 0, 0], atol=.01)

    def test_missing_and_partial(self):
        steel = track2.model(plan())["objects"][0]
        scene = dict(objects=[steel])
        points = sample_frame(scene)
        for partial in [points[:96], points+500, points[abs(points[:, 2]-1.5) < .35]]:
            rows = compare_model(scene, partial)
            self.assertFalse(rows[0]["valid"])
        with self.assertRaises(ValueError):
            compare_model(scene, np.full((40, 3), np.nan))

    def test_one_scan_cannot_move_two_design_axes(self):
        pipe = track2.model(plan())["objects"][-1]
        duplicate = dict(pipe, id=100)
        cloud = np.loadtxt(io.BytesIO(track2.sample_cloud()))
        rows = compare_model(dict(objects=[pipe, duplicate]), cloud)
        self.assertEqual([r.get("reason") for r in rows], ["shared-points"]*2)
        self.assertFalse(any(r["valid"] for r in rows))

    def test_only_accepted_geometry_changes(self):
        data = plan()
        scene = track2.model(data)
        column, beam = [next(o for o in scene["objects"] if o["type"] == k) for k in ("column", "beam")]
        stream = io.StringIO()
        np.savetxt(stream, sample_frame(scene))
        data["fusion"] = dict(xyz=stream.getvalue(), name="fixture", accepted=[column["id"]], toleranceMM=20)
        with ZipFile(io.BytesIO(track2.bundle(data))) as archive:
            fused = json.loads(archive.read("fusion.json"))
            original = json.loads(archive.read("design.json"))
            self.assertEqual(original, scene)
            for before, after in zip(scene["objects"], fused["objects"], strict=True):
                if before == column:
                    self.assertTrue(after["drawingScanCheck"]["accepted"])
                    np.testing.assert_allclose(np.subtract(after["center"], before["center"]), [.032, 0, 0], atol=.001)
                else:
                    self.assertEqual(before["center"], after["center"])
                if before == beam:
                    self.assertEqual(after["drawingScanCheck"]["state"], "outside-tolerance")
                if before["type"] == "pipe":
                    self.assertEqual(after["drawingScanCheck"]["state"], "insufficient")
            models = [ifcopenshell.file.from_string(archive.read(k+".ifc").decode()) for k in ["design", "fusion"]]
            self.assertEqual(*[{o.Tag: o.GlobalId for o in f.by_type("IfcElement")} for f in models])
            self.assertIn(b"MeasuredShiftX", archive.read("fusion.ifc"))
            self.assertNotIn(b"ScanStatus", archive.read("design.ifc"))
        data["fusion"]["accepted"] = [scene["objects"][-1]["id"]]
        with self.assertRaises(ValueError):
            track2.fused_scene(scene, data["fusion"])
