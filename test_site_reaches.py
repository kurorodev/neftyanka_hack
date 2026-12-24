import unittest

import numpy as np

from site_planes import protected,clear_cells
from site_reaches import refine,intervals
from test_steel_gaps import series


class ReachTests(unittest.TestCase):
    def test_partial_run_checked_on_reserved_points(self):
        members,p = series()
        gaps = list(intervals(members))
        p = p[abs(p[:,2])>.14]
        stats = refine(members,gaps,[{"A":p}])
        self.assertEqual(stats["added"],2)
        self.assertEqual(gaps[0]["pieces"],[3,4])
        self.assertEqual(gaps[0]["testCount"],len(p)//5)
        for o in members[2:]:
            self.assertTrue(o["steelCheck"]["passed"])
            self.assertGreaterEqual(o["steelCheck"]["common"],4)
            self.assertEqual(o["steelCheck"]["stations"],["A"])
            self.assertEqual(o["templateIds"],[1,2])
            self.assertGreater(abs(o["center"][2])-o["length"]/2,.14)

    def test_no_control_or_empty(self):
        for empty in (True,False):
            members,p = series()
            gaps = list(intervals(members))
            p[4::5,:2] += 1.
            stats = refine(members,gaps,[{} if empty else {"A":p}])
            self.assertEqual(stats["added"],0)
            self.assertEqual(stats["rejected"],int(not empty))
            self.assertEqual(len(members),2)
            self.assertFalse(gaps[0]["pieces"])

    def test_fine_cells_reserve_coarse_parents(self):
        # Occupied fine cells (-3,-1) and (-1,1) straddle the zero index.
        slab = dict(type="slab",basis=np.eye(3),center=np.array([-.15,.05,1.]),
                    size=np.array([.3,.3,0.]),footprint=dict(axis=2,shape=[3,3],
                    occupied=2,rects=[[0,0,1,1],[2,2,3,3]]))
        planes,pipes = protected([slab],np.eye(3),.20)
        coords = np.array([[-2,-1],[-1,0],[-2,0],[-1,-1],[0,0]])
        allowed = clear_cells(coords,1.,planes,pipes,.20)
        np.testing.assert_array_equal(allowed,[False,False,True,True,True])
        self.assertTrue(clear_cells(coords,1.2,planes,pipes,.20).all())
