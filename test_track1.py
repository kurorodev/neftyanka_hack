import tempfile
import unittest
from pathlib import Path

import laspy
import numpy as np
from plyfile import PlyData

from semantics import CLASSES, assign, write_ply
from track1 import external, clean


class TrackTests(unittest.TestCase):
    def test_formats_and_offset(self):
        points = np.random.default_rng(42).uniform(-2, 2, (256, 3)) + [8471.,5127.,16.]
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)/"example"
            header = laspy.LasHeader(point_format=3, version="1.2")
            header.scales = np.array([.0001]*3)
            header.offsets = np.floor(points.min(0))
            cloud = laspy.LasData(header)
            cloud.x, cloud.y, cloud.z = points.T
            for ext in (".las",".laz"):
                file = base.with_suffix(ext)
                cloud.write(file)
                local, origin, n = external(file,"m")
                self.assertEqual(n,len(points))
                np.testing.assert_allclose(local+origin,points,atol=.000051,rtol=0)
            file = base.with_suffix(".ply")
            write_ply(file,points-[8471,5127,16],[8471,5127,16],np.ones(256,dtype=int),np.full(256,77))
            local, origin, n = external(file,"m")
            np.testing.assert_allclose(local+origin,points,atol=1.e-9,rtol=0)
            self.assertTrue(np.all(PlyData.read(file)["vertex"]["object_id"]==77))

    def test_isolated_point(self):
        group = np.random.default_rng(0).normal(0,.01,(300,3))
        kept,_ = clean(np.vstack((group, [3,0,0])))
        np.testing.assert_array_equal(group,kept)

    def test_nearest_and_limits(self):
        pipe = dict(type="pipe",id=4,radius=.1,axis=[0,0,1],length=1,center=[0,0,0])
        wall = dict(type="wall",id=8,center=[.108,0,0],size=[0,1,1])
        xyz = np.array([[.1,0.,0.],[.107,0.,0.],[.1,0.,.9],[0.,0.,0.]])
        ids,labels,_ = assign(xyz,[wall,pipe],np.eye(3))
        self.assertEqual(ids.tolist(),[4,8,0,0])
        self.assertEqual([CLASSES[k] for k in labels],["pipe","wall","unassigned","unassigned"])

    def test_bend_quadrant(self):
        bend = dict(type="bend",id=9,bendRadius=1.,radius=.1,center=[.707,.707,0.],
                    bendOrigin=[0.,0.,0.],startDir=[1.,0.,0.],endDir=[0.,1.,0.])
        ids,_,_=assign(np.array([[.6,.8,.1],[-.6,.8,.1],[.6,.8,0.]]),[bend],np.eye(3))
        self.assertEqual(ids.tolist(),[9,0,0])


if __name__ == "__main__":
    unittest.main()
