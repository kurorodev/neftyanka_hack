import unittest

import numpy as np
from scan_layout import Layout,flats,flights,stair_stacks,build_layout


class LayoutTests(unittest.TestCase):
    def test_tread_sequence_and_landing(self):
        patches = [[1.,1.+.22*i,.2*i,.9,.3,18] for i in range(6)]
        runs = flights(patches)
        self.assertEqual(len(runs),1)
        self.assertEqual(runs[0]["observed"],6)
        model = Layout(np.eye(3),[])
        model.staircase(next(stair_stacks(runs)))
        self.assertEqual(sum(p["role"]=="tread" for p in model.parts),6)
        self.assertEqual(sum(p["role"]=="landing" for p in model.parts),2)
        for part in model.parts:
            self.assertTrue((part["size"]>0).all())
            np.testing.assert_allclose(np.linalg.det(part["basis"]),1.)
        self.assertFalse(flights(patches[:3]))
        self.assertFalse(flights([[1.,1.,.2*i,.9,.3,18] for i in range(6)]))

    def test_real_points_in_rotated_frame(self):
        rng = np.random.default_rng(42)
        xyz = np.vstack([rng.uniform([0,i*.2,i*.2],[.8,i*.2+.18,i*.2],(1400,3)) for i in range(5)])
        basis = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        runs = flights(list(flats(xyz@basis)))
        self.assertEqual(len(runs),1)
        self.assertEqual(runs[0]["axis"],0)
        self.assertEqual(runs[0]["observed"],5)
        self.assertIsNone(build_layout(xyz,basis,[]))

    def test_pipe_clearance(self):
        model = Layout(np.eye(3),[dict(type="pipe",axis=[0.,0.,1.],length=3.,radius=.21,center=[1.,1.,0.])])
        model.plate(np.zeros(2),np.full(2,2.),0.)
        self.assertTrue(model.parts)
        for part in model.parts:
            self.assertTrue(np.any(abs(part["center"][:2]-1.)>part["size"][:2]/2))
