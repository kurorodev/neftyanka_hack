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


class DrawingImportTests(unittest.TestCase):
    @staticmethod
    def parse(doc):
        stream = io.StringIO()
        doc.write(stream)
        return track2.drawing(stream.getvalue().encode())

    def test_nested_insert(self):
        import ezdxf
        doc = ezdxf.new(units=6)
        inner = doc.blocks.new('inside')
        inner.add_line((0, 0, 0), (4, 0, 3))
        outer = doc.blocks.new('PLAN_0')
        outer.add_blockref('inside', (1, 0))
        doc.modelspace().add_blockref('PLAN_0', (0, 2), dxfattribs={'rotation': 90, 'layer': 'ТРУБА_219'})
        data = self.parse(doc)
        self.assertEqual(data['scale'], 1000)
        e, = data['elements']
        self.assertEqual(e['kind'], 'pipe')
        self.assertEqual(e['diameter'], 219)
        np.testing.assert_allclose(e['a'], [0, 3], atol=1e-8)
        np.testing.assert_allclose(e['b'], [0, 7], atol=1e-8)
        self.assertEqual(e['dz'], 3)

    def test_polyline_dimension_and_duplicate(self):
        import ezdxf
        doc = ezdxf.new(setup=True, units=4)
        m = doc.modelspace()
        attrs = {'layer': 'BEAM'}
        m.add_polyline3d([(0, 0, 0), (0, 4000, 3000), (4000, 4000, 3000)], dxfattribs=attrs)
        m.add_line((0, 4000, 3000), (0, 0, 0), dxfattribs=attrs)
        m.add_linear_dim(base=(0, 100), p1=(0, 0), p2=(4000, 0), dxfattribs=attrs).render()
        data = self.parse(doc)
        self.assertEqual(len(data['elements']), 2)
        self.assertEqual(data['skipped'], {'точные дубли': 1, 'DIMENSION': 1})

    def test_slope_export(self):
        import csv
        data = plan()
        e = next(e for e in data['elements'] if e['kind'] == 'beam')
        e.update(a=[0, 0], b=[0, 4000], level=3000, rise=-3000)
        data['elements'] = [e]
        with ZipFile(io.BytesIO(track2.bundle(data))) as archive:
            o, = json.loads(archive.read('design.json'))['objects']
            self.assertAlmostEqual(o['length'], 5)
            np.testing.assert_allclose(o['axis'], [0, .8, -.6])
            np.testing.assert_allclose(np.array(o['basis']).T @ o['basis'], np.eye(3), atol=1e-8)
            _, row = csv.reader(io.StringIO(archive.read('schedule.csv').decode('utf-8-sig')), delimiter=';')
            self.assertEqual(list(map(float, row[-6:])), [0, 0, 3000, 0, 4000, 0])
        e['b'] = e['a']
        with self.assertRaisesRegex(ValueError, 'совпадают'):
            track2.model(data)
