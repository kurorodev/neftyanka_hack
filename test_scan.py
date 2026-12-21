import tempfile
import unittest
from pathlib import Path

import numpy as np

from scan_to_bim import read_xyz
from scan_support import coverage


class ScanTests(unittest.TestCase):
    def test_xyz_units_and_origin(self):
        points = np.random.default_rng(42).normal(size=(120, 3)) + [8471., 5127., 16.]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"scan.xyz"
            for scale, unit in [(1., "m"), (1000., "mm")]:
                np.savetxt(path, np.c_[points*scale, np.ones(len(points))])
                local, origin = read_xyz(path, unit)
                np.testing.assert_allclose(local+origin, points, rtol=0, atol=1e-8)
            points[0, 0] = np.nan
            np.savetxt(path, points)
            with self.assertRaises(ValueError):
                read_xyz(path, "m")

    def test_pipe_gap(self):
        pipe = dict(type="pipe", id=1, center=[0.,0.,0.], axis=[0.,0.,1.], radius=.1, length=1.)
        angle = np.arange(16)*np.pi/8
        ring = np.c_[np.cos(angle), np.sin(angle), np.zeros_like(angle)]*.1
        points = np.vstack([ring + [0.,0.,z] for z in (-.4,.2,.4,.7)]).astype("f4")
        result = coverage(points, [pipe])[0]
        self.assertEqual((result["bins"],result["supported"]), (5,3))
        self.assertAlmostEqual(result["longestGap"], .4)

    def test_profile_needs_both_flanges(self):
        beam = dict(type="beam", id=2, center=[0.,0.,0.], axis=[0.,0.,1.],
                    basis=np.eye(3).tolist(), size=[.2,.3,.2], length=.2)
        points = np.array([[0.,y,0.] for y in (-.06,0.,.06)] +
                          [[x,y,0.] for y in (-.15,.15) for x in (-.09,.04,.09)], dtype="f4")
        self.assertEqual(coverage(points, [beam])[0]["supported"], 1)
        self.assertEqual(coverage(points[:-3], [beam])[0]["supported"], 0)
