import unittest

import numpy as np

from planar import is_panel, footprint_mask
from site_planes import checked_mask
from wall_detail import recover, link, edge_length


def panel(x=0.,y=0.,key=1):
    return dict(id=key,type="wall",method="wall-grid",basis=np.eye(3),
                center=np.array([x,y+1.,1.]),size=np.array([0.,2.,2.]),area=4.,
                stationsSeen=["A","B"],sharedCells=80,
                footprint=dict(axis=0,shape=[10,10],occupied=100,rects=[[0,0,10,10]]),
                levelCheck=dict(multiScan=True,checkedCells=100,median=.003,rects=[[0,0,10,10]]))


def cell(y,z=.1):
    return np.array([[0.,y+dy,z+dz] for dy in (-.07,0.,.07) for dz in (-.07,0.,.07)])


class WallDetailTests(unittest.TestCase):
    def test_extension_preserves_world_coordinates(self):
        wall = panel()
        points = np.vstack([cell(-.1),cell(-.5),cell(2.1,2.1)])
        recover([wall],[],[(0,"A",points),(0,"B",points+[.004,.002,0.])])
        self.assertTrue(is_panel(wall))
        self.assertEqual(wall["denseCheck"]["added"],1)
        self.assertAlmostEqual(wall["area"],4.04)
        np.testing.assert_allclose(wall["center"],[0.,.9,1.])
        mask = footprint_mask(wall["footprint"])
        self.assertEqual(mask[0].sum(),1)
        self.assertTrue(mask[1:].all())
        np.testing.assert_array_equal(checked_mask(wall),mask)
        self.assertEqual(wall["levelCheck"]["rects"],[[1,0,11,10]])

    def test_single_station_and_stripes_rejected(self):
        p = cell(2.1)
        line = p*[1.,1.,0.]+[0.,0.,.1]
        for a,b in [(p,p+[.019,0.,0.]),(line,line),(p,p[:1])]:
            wall = panel()
            recover([wall],[],[(0,"A",a),(0,"B",b)])
            self.assertNotIn("denseCheck",wall)

    def test_guard_pipe_and_existing_surface(self):
        p = cell(2.1)
        pipe = dict(type="pipe",center=np.array([0.,2.1,0.]),axis=np.array([0.,0.,1.]),
                    length=2.,radius=.1)
        for obj in [pipe,panel(y=2.,key=2)]:
            wall = panel()
            recover([wall],[obj],[(0,"A",p),(0,"B",p)])
            self.assertNotIn("denseCheck",wall)

    def test_pair_requires_checked_contiguous_edges(self):
        a,b = panel(),panel(.006,2.2,2)
        self.assertFalse(link([a,b]))
        p = np.vstack([cell(2.1,z) for z in (.1,.3,.5)])
        recover([a,b],[],[(0,"A",p),(0,"B",p)])
        self.assertEqual(link([a,b]),[dict(ids=[1,2],shared=.6,offset=.006)])
        b["center"][0] = .014
        self.assertFalse(link([a,b]))
        self.assertEqual(edge_length({(0,i) for i in range(10)},{(1,i) for i in (0,1,3,4)}),0.)
