import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from geometry import frame
from semantics import CLASSES, assign
from shells import shells


def patch(radius=2.3, span=125., slope=0., height=3.2):
    rng = np.random.default_rng(42)
    angle = np.deg2rad(166+rng.uniform(0, span, 6500))
    z = rng.uniform(-height/2, height/2, len(angle))
    r = radius+z*slope+rng.normal(0,.002,len(z))
    xyz = np.c_[r*np.cos(angle),r*np.sin(angle),z]+[3.,-4.,.5]
    return np.vstack([xyz, rng.uniform(-6,6,(800,3))])


class ShellTests(unittest.TestCase):
    def test_partial_arc_and_basis(self):
        points = patch()
        rot = Rotation.from_euler("xyz",[.1,-.2,.3]).as_matrix()
        xyz, normals, basis = frame(points)
        result = list(shells(xyz,normals,rot @ basis))
        self.assertEqual(len(result),1)
        o = result[0]
        self.assertAlmostEqual(o["radius"],2.3,delta=.01)
        self.assertAlmostEqual(o["length"],3.2,delta=.14)
        self.assertAlmostEqual(np.rad2deg(o["sweep"]),125,delta=6)
        np.testing.assert_allclose(o["center"],rot @ [3.,-4.,.5],atol=.04)
        self.assertEqual(np.array(o["grid"]).sum(),o["support"])
        self.assertLess(o["halfRadiusDelta"],.01)
        self.assertFalse(o["functionConfirmed"])
        o["id"]=7
        ids, _, _ = assign(points @ rot.T,[o],rot)
        self.assertGreater((ids[:6500]==7).mean(),.85)

    def test_short_arcs_rings_cones_and_pipes(self):
        for params in (dict(span=37),dict(height=.38),dict(slope=.12),dict(radius=.32)):
            with self.subTest(**params):
                self.assertEqual(list(shells(*frame(patch(**params)))),[])

    def test_do_not_bridge_missing_band(self):
        points = patch()
        kept = points[np.abs(points[:, 2]-.5) > .3]
        self.assertEqual(list(shells(*frame(kept))),[])

    def test_endpoints_exclude_back_and_caps(self):
        o = dict(type="shell",id=4,axis=[0,0,1],startDir=[1,0,0],
                 radius=2.,center=[0.,0.,0.],length=3.,sweep=np.pi/2)
        points = np.array([[2,0,0],[0,2,0],[0,-2,0],[0,0,1.5],[2,0,1.6],[2.014,0,0]])
        ids, labels, _ = assign(points,[o],np.eye(3))
        self.assertEqual(ids.tolist(),[4,4,0,0,0,4])
        self.assertEqual(labels.tolist(),[7,7,0,0,0,7])
        self.assertEqual(CLASSES[7],"shell")


if __name__ == "__main__":
    unittest.main()
