import unittest

import numpy as np
from scipy.spatial import cKDTree

from pipe_links import link_pipes
from steel_ends import refine_steel


def straight(x, ident):
    return dict(id=ident, type="pipe", axis=[1.,0.,0.], radius=.1, length=1.,
                center=[x,0.,0.], method="geometry", support=200, residual=.002)


def tube():
    x, theta = np.meshgrid(np.linspace(-.15,.15,26),np.linspace(0,2*np.pi,34))
    return np.c_[x.ravel(),.1*np.cos(theta.ravel()),.1*np.sin(theta.ravel())]


def connector(points, extra=()):
    objects = [straight(-.65,1), straight(.65,2), *extra]
    link_pipes(objects,points,cKDTree(points))
    return objects


class ContinuityTests(unittest.TestCase):
    def test_fill_measured_run(self):
        a,b,link = connector(tube())
        self.assertEqual(link["method"],"scan-link")
        self.assertEqual(link["ends"],[1,-1])
        self.assertAlmostEqual(link["length"],.3)
        np.testing.assert_allclose(link["center"],[0,0,0],atol=1.e-7)

    def test_reject_bands_flange_and_missing_data(self):
        p = tube()
        collar = p[abs(p[:,0])<.025]*[1.,1.4,1.4]
        for points in (p[abs(p[:,0])>.035],p[p[:,1]>.09],np.vstack([p,collar]),p[:0]):
            objects = connector(points)
            self.assertEqual(len(objects),2)
            self.assertEqual(objects[0]["gapReviews"][0]["pipeIds"], [1,2])

    def test_busy_or_obstructed(self):
        bend = dict(type="bend",id=3,ends=[1,-1],pipeIds=[1,4])
        self.assertEqual(len(connector(tube(),[bend])),3)
        existing = dict(straight(0.,3), length=.2)
        self.assertEqual(len(connector(tube(),[existing])),3)

    def test_steel_measurement(self):
        obj = dict(type="column",profile="I",id=1,axis=[0.,0.,1.],basis=np.eye(3),
                   size=[.24,.32,2.],center=[0.,0.,0.],length=2.)
        z,x = np.meshgrid(np.arange(1.002,1.46,.004),[-.09,-.06,.06,.09])
        web = np.c_[np.zeros(x.size), x.ravel(), z.ravel()]
        flange = np.c_[x.ravel(),np.full(x.size,.16),z.ravel()]
        points = np.vstack([web,flange,flange*[1,-1,1]])
        for cloud in (points[abs(points[:,2]-1.23)>.05], points[:2*len(web)]):
            item = obj.copy()
            refine_steel([item],cloud)
            extension = item["length"]-2
            if len(cloud)==2*len(web):
                self.assertEqual(extension,0)
            else:
                self.assertTrue(.14 < extension < .2)
            self.assertAlmostEqual(item["center"][2]-item["length"]/2,-1.)
            self.assertEqual(item["length"],item["size"][2])
            refine_steel([item],points)
            self.assertAlmostEqual(item["length"],2+extension)
