import unittest

import numpy as np

from joint_context import check_band, patches
from planar import is_panel, triangles


class JointContextTests(unittest.TestCase):
    def setUp(self):
        self.gap = dict(axis=np.array([0.,0.,1.]),center=np.zeros(3),
                        radius=.12,length=.45,pipeIds=[5,9])

    def test_ring_requires_pipe_on_both_sides(self):
        angle,z = np.meshgrid(np.linspace(-np.pi,np.pi,32,endpoint=False),
                              np.arange(-.16,.16,.002))
        r = np.where(abs(z)<.04,.17,.12)
        p = np.c_[(r*np.cos(angle)).ravel(),(r*np.sin(angle)).ravel(),z.ravel()]
        fit = check_band(self.gap,{"A":p},p)
        self.assertAlmostEqual(fit["radius"],.17)
        self.assertEqual(fit["sources"],["A"])
        self.assertIsNone(check_band(self.gap,{"A":p[p[:,2]<.04]},p))
        self.assertIsNone(check_band(self.gap,{},p[:0]))

    def test_open_surfaces_and_repeated_observations(self):
        x,y = np.meshgrid(np.arange(-1.45,1.46,.025),np.arange(-1.45,1.46,.025))
        p = np.c_[x.ravel(),y.ravel(),np.full(x.size,.14)]
        p = np.vstack((p,p-[0.,0.,.26]))
        used = {}
        self.assertEqual(patches(self.gap,{"A":p},np.eye(3),used),[])
        scans = {"A":p,"B":p+.001}
        result = patches(self.gap,scans,np.eye(3),used)
        self.assertEqual(len(result),2)
        for obj in result:
            self.assertTrue(is_panel(obj))
            vertices,_ = triangles(obj)
            points = vertices+obj["center"]
            self.assertGreater(np.linalg.norm(points[:,:2],axis=1).min(),.12)
            self.assertGreater(obj["sharedCells"],8)
            self.assertFalse(is_panel(dict(obj,stationsSeen=["A"])))
        self.assertEqual(patches(self.gap,scans,np.eye(3),used),[])

    def test_vertical_wall_is_not_a_platform(self):
        y,z = np.meshgrid(np.arange(-1.5,1.5,.02),np.arange(-.22,.22,.002))
        p = np.c_[np.full(y.size,.23),y.ravel(),z.ravel()]
        self.assertFalse(patches(self.gap,{"A":p,"B":p+.002},np.eye(3),{}))
