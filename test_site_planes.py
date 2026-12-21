import unittest

import numpy as np

from planar import footprint_mask, is_panel
from site_planes import cells, cloud_surfaces, ordered, recover


def floor(seed, level=0.):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-2,2,(50000,2))
    xy = xy[(abs(xy)>.6).any(1)]
    return np.column_stack((xy,rng.normal(level,.001,len(xy))))


class LevelTests(unittest.TestCase):
    def test_external_opening_and_height_bins(self):
        for level in (0.,.015):
            items = cloud_surfaces(floor(1,level),np.eye(3),[])
            self.assertEqual(len(items),1)
            o = items[0]
            self.assertTrue(is_panel(o))
            self.assertAlmostEqual(o["center"][2],level,places=3)
            mask = footprint_mask(o["footprint"])
            self.assertFalse(mask[8:12,8:12].any())
            self.assertLessEqual(o["area"],15.)
            self.assertFalse(o["levelCheck"]["multiScan"])

    def test_one_wall_cannot_create_a_floor(self):
        p = floor(1)
        p[:,[0,2]] = p[:,[2,0]]
        self.assertEqual(cloud_surfaces(p,np.eye(3),[]),[])

    def test_vertical_opening_and_duplicate_planes(self):
        from site_planes import wall_surfaces
        from semantics import distance
        for axis in (0,1):
            p = floor(3,.015)
            p[:,[axis,2]] = p[:,[2,axis]]
            walls = wall_surfaces(p,np.zeros(3),np.eye(3),[])
            self.assertEqual(len(walls),1)
            wall = walls[0]
            self.assertTrue(is_panel(wall))
            self.assertFalse(is_panel(dict(wall,type="slab")))
            self.assertEqual(wall["footprint"]["axis"],axis)
            self.assertEqual(wall["size"][axis],0)
            self.assertFalse(footprint_mask(wall["footprint"])[8:12,8:12].any())
            self.assertTrue(np.isinf(distance(np.zeros((1,3)),wall,np.eye(3))[0]))
            self.assertFalse(wall_surfaces(p,np.zeros(3),np.eye(3),walls))

    def test_rotated_corner_and_gap(self):
        from site_planes import add_levels
        from scipy.spatial.transform import Rotation
        rot = Rotation.from_euler("z",.38).as_matrix()
        rng = np.random.default_rng(42)
        xy = rng.uniform(0.,4.,(25000,2))
        face = np.c_[xy,rng.normal(0.,.001,len(xy))]
        for gap in (0.,.6):
            p = np.vstack([face,face[:,[2,0,1]]+[0.,0.,gap]])
            rng.shuffle(p)
            items,meta = [],{}
            add_levels(items,p@rot.T,np.zeros(3),np.eye(3),meta,cloud="example.laz")
            self.assertEqual(len(items),2)
            self.assertEqual(meta["surfaceEdges"],int(gap==0.))
            self.assertEqual(items[1]["type"],"wall")
            self.assertAlmostEqual(abs(items[1]["basis"][:,items[1]["footprint"]["axis"]]@rot[:,0]),1.,places=5)
            if not gap:
                for o,other in (items,items[::-1]):
                    edge = o["footprint"]["neighbours"][0]
                    self.assertEqual(edge["id"],other["id"])
                    self.assertGreater(edge["shared"],3.)

    def test_pipe_clearance_and_no_duplicate(self):
        pipe = dict(type="pipe",center=np.array([1.,1.,0.]),axis=np.array([0.,0.,1.]),
                    radius=.16,length=3.)
        p = floor(42)
        surfaces = cloud_surfaces(p,np.eye(3),[pipe])
        self.assertEqual(len(surfaces),1)
        mask = footprint_mask(surfaces[0]["footprint"])
        self.assertFalse(mask[14:16,14:16].any())
        self.assertFalse(cloud_surfaces(p,np.eye(3),[pipe,*surfaces]))

    def test_multiple_stations_and_control_points(self):
        samples = [floor(3,.014),floor(5,.014)]
        rows = [cells(p) for p in samples]
        votes = np.vstack([np.column_stack((m,np.full(len(m),i))) for i,m in enumerate(rows)])
        held = [ordered(floor(i,.014)) for i in (9,10)]
        def run(v,check):
            return recover(v,check,["A","B"],np.eye(3),[])
        found = run(votes,lambda i:held[i])
        self.assertEqual(len(found),1)
        self.assertTrue(is_panel(found[0]))
        self.assertEqual(found[0]["stationsSeen"],["A","B"])
        self.assertFalse(run(votes[votes[:,5]==0],lambda i:held[i]))
        self.assertFalse(run(votes,lambda i:held[i]+[0.,0.,.020]))
        self.assertFalse(run(votes,lambda i:held[i][:0]))
