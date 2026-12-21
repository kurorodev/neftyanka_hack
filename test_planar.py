import unittest

import numpy as np

from planar import trace_planes, is_panel, triangles, footprint_mask
from semantics import assign


def plane(identifier, axis, level, cut=False, shift=0.):
    # Wall and floor share an edge along X. Rotate them together into scan XYZ.
    basis = np.array([[.8,-.6,0],[.6,.8,0],[0,0,1.]])
    u,v = np.mgrid[0:6.01:.04,0:4.01:.04].reshape(2,-1)
    if cut:
        keep = ~(((u>1)&(u<2)&(v<2.2)) | ((u>3)&(u<5)&(v>1)&(v<3)))
        u,v = u[keep],v[keep]
    points = np.insert(np.column_stack((u+shift,v)),axis,level,axis=1)
    return dict(id=identifier,type="wall" if axis==1 else "slab",basis=basis,
                center=basis @ points.mean(0),size=np.ptp(points,axis=0),
                residual=.002,_patch=points)


class Planes(unittest.TestCase):
    def test_intersection_and_gaps(self):
        floor,wall = plane(1,2,0),plane(2,1,0,cut=True)
        trace_planes([floor,wall])
        self.assertTrue(is_panel(floor) and is_panel(wall))
        self.assertNotIn("_patch",floor)
        self.assertEqual(wall["footprint"]["neighbours"][0]["id"],1)
        self.assertAlmostEqual(floor["area"],24.)
        self.assertTrue(17 < wall["area"] < 20)
        basis = wall["basis"]
        xyz = np.array([[1.5,0,1],[4,0,2],[4,0,3.8],[5.5,.1,2]]) @ basis.T
        ids,_,_ = assign(xyz,[wall],basis)
        np.testing.assert_array_equal(ids,[0,0,2,0])
        vertices,faces = triangles(wall)
        self.assertEqual(len(faces),2*wall["footprint"]["occupied"])
        centres = vertices[faces].mean(axis=1)
        order = [2,0,1]
        local = np.zeros_like(centres)
        local[:,order] = centres
        xyz = local @ basis.T + wall["center"]
        ids,_,_ = assign(xyz,[wall],basis)
        self.assertTrue(np.all(ids==2))

    def test_parallel_and_disjoint(self):
        items = [plane(1,2,0),plane(2,2,4),plane(3,1,0,shift=7)]
        trace_planes(items)
        self.assertTrue(all(o["footprint"]["broad"] for o in items))
        self.assertFalse(any(map(is_panel,items)))

    def test_visible_gap(self):
        floor,wall = plane(1,2,0),plane(2,1,-.14)
        trace_planes([floor,wall])
        self.assertFalse(is_panel(floor) or is_panel(wall))
        self.assertAlmostEqual(floor["area"],24.)

    def test_invalid_grid(self):
        with self.assertRaises(ValueError):
            footprint_mask(dict(shape=[4,4],rects=[[-1,0,4,4]],occupied=4))
