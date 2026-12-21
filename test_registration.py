import base64
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from registration import Scan, align, register_inputs
from track1 import external


class RegistrationTests(unittest.TestCase):
    def test_external_mm_and_project_transform(self):
        rng = np.random.default_rng(42)

        def room():
            parts = []
            for lo, hi in [
                ((-4,-3,0),(4,3,0)), ((-4,-3,0),(-4,3,3)),
                ((-4,3,0),(4,3,3)), ((1,-2,0),(1,1,1.5)),
                ((-1,-1,0),(3,-1,2.2)), ((3,0,.7),(3,2,3))
            ]:
                parts.append(rng.uniform(lo, hi, size=(5000,3)))
            return np.vstack(parts) + rng.normal(0, .002, (30000,3))

        anchor = np.array([8470., 5080., 30.])
        rot = Rotation.from_euler("xyz", [.8,-.4,116.], degrees=True).as_matrix()
        translation = np.array([1.54,-2.62,.35])
        first, later = room(), room()
        later = later[later[:,0] > -3.2]
        native = (later-translation) @ rot
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"one.xyz", Path(tmp)/"two.xyz"
            np.savetxt(a, (first+anchor)*1000, fmt="%.3f")
            np.savetxt(b, native*1000, fmt="%.3f")
            args = SimpleNamespace(station=None, cloud=a, align=[str(b)], units="mm")
            points, origin, n, reports, previews = register_inputs(args, external, None)
        self.assertEqual(n, len(first)+len(later))
        self.assertNotIn("rcpComparison",reports[1])
        np.testing.assert_allclose(np.asarray(reports[0]["toProject"]),np.eye(4))
        matrix = np.asarray(reports[1]["toProject"])
        actual = native @ matrix[:3,:3].T + matrix[:3,3]
        np.testing.assert_allclose(actual, points[len(first):]+origin, atol=1e-6, rtol=0)
        np.testing.assert_allclose(actual, later+anchor, atol=.005, rtol=0)
        preview = np.frombuffer(base64.b64decode(previews[1]["after"]), dtype="<f4")
        np.testing.assert_allclose(preview.reshape(-1,3), points[len(first):], atol=1e-6)

    def test_plane_does_not_constrain_pose(self):
        p = np.random.default_rng(7).uniform(-3,3,(5000,3))
        p[:,2] = 0
        with self.assertRaises(ValueError):
            align(Scan(p), Scan(p+[1,2,3]))

    def test_bad_samples(self):
        points = np.random.default_rng(8).uniform(-3,3,(5000,3))
        for p in (points[:499], np.zeros_like(points), points*1000, np.full_like(points,np.nan)):
            with self.assertRaises(ValueError):
                Scan(p)


if __name__ == "__main__":
    unittest.main()
