import io
import unittest
from collections import Counter

import numpy as np

from make_platform import OUT, make
from platform_dxf import read_plans
from track2 import compare, drawing, model, platform_cloud


class PlatformTests(unittest.TestCase):
    def test_plans(self):
        plan = drawing((OUT / 'KU02.dxf').read_bytes())
        self.assertEqual(plan['floors'], [0, 3200, 6400, 9600])
        objects = model(plan)['objects']
        counts = Counter(o['type'] for o in objects)
        self.assertEqual(len(objects), 455)
        self.assertEqual(counts['tread'], 36)
        inclines = [abs(o['axis'][2]) for o in objects if o['type'] == 'brace']
        self.assertEqual(len(inclines), 8)
        self.assertTrue(all(0 < dz < 1 for dz in inclines))

    def test_edited_dxf(self):
        doc = make()
        line = next(e for e in doc.blocks['PLAN_0'] if e.dxf.layer.startswith('TX_PIPE'))
        line.dxf.end = (1999, 2222)
        plan = read_plans(doc)
        self.assertEqual(next(e['b'] for e in plan['elements'] if e['kind'] == 'pipe'), [1999, 2222])
        doc.units = 6
        with self.assertRaises(ValueError):
            read_plans(doc)

    def test_comparison(self):
        scene = model(drawing((OUT / 'KU02.dxf').read_bytes()))
        results = compare(scene, np.loadtxt(io.BytesIO(platform_cloud())))
        self.assertEqual(len(results), 12)
        self.assertTrue(all(r['valid'] for r in results))
        self.assertEqual(sorted(round(r['shift'][2]) for r in results if r['mm'] > 20),
                         [-38, 42, 65])

    def test_no_overlapping_beam_axes(self):
        from itertools import combinations
        parts = drawing((OUT / 'KU02.dxf').read_bytes())['elements']
        for a, b in combinations([e for e in parts if e['kind'] == 'beam'], 2):
            if a['level'] != b['level']:
                continue
            for k in (0, 1):
                if len({e[p][k] for e in (a, b) for p in ('a', 'b')}) == 1:
                    (x, y), (u, v) = [sorted(e[p][1-k] for p in ('a', 'b')) for e in (a, b)]
                    self.assertLessEqual(min(y, v), max(x, u), (a, b))

    def test_pipe_clearance_at_rails(self):
        parts = drawing((OUT / 'KU02.dxf').read_bytes())['elements']
        for pipe in (e for e in parts if e['kind'] == 'pipe'):
            for rail in (e for e in parts if e['kind'] == 'rail' and not e['rise']):
                if all(max(min(e['a'][i], e['b'][i]) for e in (pipe, rail))
                       <= min(max(e['a'][i], e['b'][i]) for e in (pipe, rail)) for i in (0, 1)):
                    clearance = abs(pipe['level']-rail['level'])-(pipe['diameter']+rail['depth'])/2
                    self.assertGreater(clearance, 0, (pipe, rail))

    def test_unmapped_geometry(self):
        doc = make()
        doc.modelspace().add_line((1, 0), (2, 0))
        with self.assertRaisesRegex(ValueError, 'вне блоков'):
            read_plans(doc)
        doc = make()
        doc.blocks['PLAN_3200'].add_line((1, 0), (2, 0))
        with self.assertRaisesRegex(ValueError, 'слоя'):
            read_plans(doc)
