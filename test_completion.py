"""Regression tests for the second pass over registered, partially classified scans."""
import unittest

import numpy as np
from planar import is_panel, triangles
from plant_relief import grid_parts, complete
from plant_pipes import check_pipe, filter_pipes, sections
from semantics import assign, distance


class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.basis = np.eye(3)
        x,y = np.meshgrid(np.arange(.025,2,.05),np.arange(.025,2,.05))
        # Two measured levels with a shared opening.
        keep = (x<.75)|(x>1.25)|(y<.75)|(y>1.25)
        xyz = np.column_stack((x[keep],y[keep],.04*x[keep]+.02*y[keep]))
        self.xyz = np.vstack([xyz,xyz+[0,0,.8]])
        self.hold = np.random.default_rng(42).random(len(self.xyz))<.25

    def test_slopes_and_openings(self):
        for axis in (0,1,2):
            xyz = np.roll(self.xyz,axis-2,axis=1)
            grids = list(grid_parts(xyz,self.hold,self.basis,axis,.25))
            self.assertEqual(len(grids),2)
            for i,o in enumerate(grids,1):
                o["id"] = i
                self.assertTrue(is_panel(o))
                coords,faces = triangles(o)
                self.assertGreater(np.ptp(coords[:,2]),.06)
                a,b,c = coords[faces].transpose(1,0,2)
                self.assertAlmostEqual(o["area"],np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()/2)
                probes = (a+b+c)/3
                frame = np.roll(self.basis,-(axis+1),axis=1)
                np.testing.assert_allclose(distance(probes@frame.T+o["center"],o,self.basis),0,atol=1e-8)
            probes = np.roll([[1.,1.,.06],[1.,1.,.86],[.5,.5,.43]],axis-2,axis=1)
            ids,_,_ = assign(np.vstack([xyz,probes]),grids,self.basis)
            self.assertTrue(ids[:-3].all())
            self.assertFalse(ids[-3:].any())

    def test_without_control_or_inconsistent_height(self):
        self.assertFalse(list(grid_parts(self.xyz,np.zeros(len(self.xyz),bool),self.basis,2,.25)))
        points = self.xyz.copy()
        points[self.hold,2] += .12
        self.assertFalse(list(grid_parts(points,self.hold,self.basis,2,.25)))
        o = next(grid_parts(self.xyz,self.hold,self.basis,2,.25))
        o["footprint"]["offsetsMM"][0][3] += 20
        with self.assertRaises(ValueError):
            triangles(o)

    def test_second_pass_preserves_original_objects(self):
        meta = dict(width=14.,tiles=[dict(code="+0/+0",objects=0)],multiBlock=0)
        objects = []
        complete(objects,self.xyz,self.basis,meta,lambda text:None)
        self.assertEqual(len(objects),2)
        self.assertEqual(meta["completion"]["pipes"],0)
        self.assertEqual(meta["tiles"][0]["objects"],2)
        ids,_,_ = assign(self.xyz,objects,self.basis)
        self.assertTrue(ids.all())
        complete(objects,self.xyz,self.basis,meta,lambda text:None)
        self.assertEqual([o["id"] for o in objects],[1,2])

    def test_cylinder_requires_both_axial_and_angular_support(self):
        theta,z = np.meshgrid(np.linspace(-2,2,48),np.linspace(0,3,80))
        n = np.c_[np.cos(theta.ravel()),np.sin(theta.ravel()),np.zeros(theta.size)]
        xyz = n*.115 + [1.,2.,0.]
        xyz[:,2] = z.ravel()
        o = next(sections(xyz,n,2,self.basis))
        self.assertAlmostEqual(o["radius"],.115,places=5)
        self.assertIsNotNone(check_pipe(o,xyz))
        self.assertIsNone(check_pipe(o,xyz[z.ravel()<.5]))
        self.assertIsNone(check_pipe(o,xyz[abs(theta.ravel())<.2]))
        result,ids = filter_pipes([o,dict(o)],[],xyz,np.zeros(len(xyz),dtype=int),self.basis)
        self.assertEqual(len(result),1)
        self.assertTrue(ids.all())
        result,_ = filter_pipes([dict(o)],result,xyz,np.zeros(len(xyz),dtype=int),self.basis)
        self.assertFalse(result)
