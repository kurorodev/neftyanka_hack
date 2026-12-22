import unittest

import numpy as np
from continuity import frame_draft,steel_conflict,crosses
from scan_mesh import reference,unpack
from steel_gaps import intervals


def column(i,z):
    return dict(type="column",profile="I",id=i,method="repeated-flange",
                center=np.array([0.,0.,z]),axis=np.eye(3)[:,2],basis=np.eye(3),
                size=np.array([.4,.4,2.]),length=2.,columnGroup="C1")


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        self.parts = [column(i,z) for i,z in enumerate((-2.6,0.,2.6),1)]
        self.gaps = list(intervals(self.parts))
        for g in self.gaps:
            g["pieces"] = []
        self.xyz = np.column_stack((np.full(60,.12),np.full(60,.2),np.linspace(1.05,1.55,60)))

    def test_bounded_interpolation_is_a_separate_hypothesis(self):
        add = frame_draft(self.parts,self.gaps,self.xyz)
        self.assertEqual(len(add),1)
        self.assertTrue(add[0]["inferred"])
        self.assertAlmostEqual(add[0]["length"],.6)
        self.assertEqual(len(self.parts),3)
        self.assertFalse(frame_draft(self.parts,self.gaps,self.xyz[:0]))
        self.parts[0]["columnGroup"] = "other"
        self.assertFalse(frame_draft(self.parts,self.gaps,self.xyz))

    def test_crossing_pipe_prevents_interpolation(self):
        pipe = dict(type="pipe",id=4,axis=np.array([1.,0.,0.]),radius=.15,
                    length=2.,center=np.array([0.,0.,1.3]))
        self.assertFalse(frame_draft(self.parts+[pipe],self.gaps,self.xyz))
        self.assertTrue(crosses(pipe,dict(pipe,center=np.array([1.8,0.,1.3]))))
        self.assertFalse(crosses(pipe,dict(pipe,center=np.array([1.,.4,1.3]))))

    def test_web_tangency_is_not_an_additional_pipe(self):
        pipe = dict(axis=np.array([0.,0.,1.]),radius=.04,length=.8,center=np.array([.04,.16,0.]))
        self.assertTrue(steel_conflict(pipe,self.parts))
        pipe["center"][0] += .35
        self.assertFalse(steel_conflict(pipe,self.parts))

    def test_open_floor_wall_corner_is_not_a_pipe(self):
        from site_tiles import corner_fit
        from scipy.spatial import cKDTree
        rng = np.random.default_rng(38)
        x,y = rng.uniform([-2.,0.],[2.,.5],(12000,2)).T
        p = np.c_[x,y,np.zeros_like(x)]
        points = np.vstack([p,p[:,[0,2,1]]])
        pipe = dict(type="pipe",axis=np.array([1.,0.,0.]),radius=.11,
                    center=np.array([0.,.11,.11]),length=4.)
        self.assertTrue(corner_fit(pipe,points,cKDTree(points),boundary=True))
        angle = rng.uniform(-np.pi,np.pi,len(x))
        tube = np.c_[x,.11+.11*np.sin(angle),.11+.11*np.cos(angle)]
        self.assertFalse(corner_fit(pipe,tube,cKDTree(tube),boundary=True))

    def test_reference_mesh_does_not_span_openings_or_depth_steps(self):
        rng = np.random.default_rng(128)
        xy = rng.uniform(-2,2,(50000,2))
        xy = xy[(abs(xy)>.6).any(1)]
        xyz = np.c_[xy,(xy[:,0]>0).astype(float)]
        surface = reference(xyz,np.eye(3),[])
        v,f = unpack(surface)
        self.assertGreater(len(f),1000)
        self.assertTrue((abs(v[f].mean(1)[:,:2])>.48).any(1).all())
        self.assertTrue((np.ptp(v[f][:,:,2],axis=1)<.01).all())
