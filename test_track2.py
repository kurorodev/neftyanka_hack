import io
import json
import unittest
from zipfile import ZipFile

import numpy as np

import track2


def plan():
    data = track2.drawing(track2.demo())
    for item in data["elements"]:
        item.update(level={"column": 0, "beam": 3000, "pipe": 3400}.get(item["kind"], 0),
                    width=200, depth=300, height=3150, source="Test template")
    return data


class DrawingTests(unittest.TestCase):
    def test_layers_and_units(self):
        data = plan()
        self.assertEqual(data["scale"], 1.)
        scene = track2.model(data)
        self.assertEqual(len(scene["objects"]), 21)
        pipe = scene["objects"][-2]
        self.assertAlmostEqual(pipe["length"], 13.4)
        self.assertAlmostEqual(pipe["radius"], .1625)
        np.testing.assert_allclose(pipe["center"], [6, 2, 3.4])
        data["scale"] = None
        with self.assertRaises(ValueError):
            track2.model(data)

    def test_manual_pdf(self):
        from PIL import Image
        f = io.BytesIO()
        Image.new("RGB", (200, 100), "white").save(f, "PDF")
        page = track2.pdf_page(f.getvalue(), 0)
        self.assertEqual(page["width"], 2400)
        self.assertIsNone(page["scale"])
        self.assertFalse(page["elements"])
        with self.assertRaises(ValueError):
            track2.pdf_page(f.getvalue(), 1)

    def test_deviations(self):
        scene = track2.model(plan())
        points = np.loadtxt(io.BytesIO(track2.sample_cloud()))
        rows = track2.compare(scene, points)
        np.testing.assert_allclose([r["shift"][2] for r in rows], [3, 65, -18], atol=.25)
        self.assertEqual([r["id"] for r in rows if r["mm"] > 20], [26])
        self.assertFalse(any(row["valid"] for row in track2.compare(scene, points[:40])))

    def test_reviewed_export(self):
        data = plan()
        data["changes"] = {"26": [0., 0., 65.]}
        with ZipFile(io.BytesIO(track2.bundle(data))) as archive:
            for name in ("design", "reviewed"):
                self.assertIn(b"IFC4", archive.read(name+".ifc"))
            original = json.loads(archive.read("design.json"))
            revised = json.loads(archive.read("reviewed.json"))
            self.assertAlmostEqual(original["objects"][-2]["center"][2], 3.4)
            self.assertAlmostEqual(revised["objects"][-2]["center"][2], 3.465)
            self.assertIn(b"DesignDiameter", archive.read("design.ifc"))
            self.assertNotIn(b"ScannedDiameter", archive.read("design.ifc"))
            self.assertNotIn(b"FitResidual", archive.read("design.ifc"))

    def test_reject_longitudinal_change(self):
        with self.assertRaises(ValueError):
            track2.adjust(track2.model(plan()), {"26": [100, 0, 0]})
