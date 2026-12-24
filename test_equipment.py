import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from equipment import inspect,extension
from planar import is_panel


def setup():
    basis = Rotation.from_euler("xyz",[.1,-.28,.6]).as_matrix()
    centre = np.array([3.,4.,.25])
    theta,z = np.meshgrid(np.linspace(0,2*np.pi,96,endpoint=False),np.arange(.01,2.,.01))
    wall = np.c_[np.cos(theta.ravel()),np.sin(theta.ravel()),z.ravel()]
    theta,r = np.meshgrid(theta[0],np.arange(.05,1.,.04))
    disk = np.c_[(r*np.cos(theta)).ravel(),(r*np.sin(theta)).ravel(),np.full(r.size,2.)]
    o = dict(id=1,type="shell",center=centre+.95*basis[:,2],axis=basis[:,2],startDir=basis[:,0],
             radius=1.,length=1.9,sweep=6.22)
    cap = dict(id=2,type="slab",center=centre+2*basis[:,2],basis=basis,size=np.array([2.,2.,0.]),
               area=3.12,footprint=dict(axis=2,broad=True,neighbours=[]))
    return o,cap,wall,disk,lambda p:p@basis.T+centre


class EquipmentTests(unittest.TestCase):
    def test_tilted_lid_and_axis(self):
        o,cap,wall,disk,world = setup()
        inspect([o,cap],world(np.vstack((wall,disk))))
        self.assertEqual(o["topCheck"]["sectors"],12)
        self.assertEqual(cap["shellId"],1)
        self.assertTrue(is_panel(cap))
        self.assertAlmostEqual(o["length"],2.)
        self.assertIn("disk",cap)
        self.assertAlmostEqual(cap["area"],np.pi)
        self.assertEqual(np.sum(o["shellCheck"]["grid"]),o["shellCheck"]["within"])
        from semantics import distance
        q = world(np.array([[.99,0.,2.],[1.2,0.,2.]]))
        np.testing.assert_allclose(distance(q,cap,np.eye(3)),[0.,.2],atol=1e-8)
        np.testing.assert_allclose(o["center"]+o["axis"]*o["length"]/2,cap["center"])
        self.assertEqual(o["shellCheck"]["shared"],0)

    def test_reject_ambiguous_or_incomplete_tops(self):
        for case in ("shelf","offset","blind","ring","duplicate","edge","partial"):
            o,cap,wall,disk,world = setup()
            objects = [o,cap]
            if case=="shelf":
                disk = np.vstack((disk,disk*[1.22,1.22,1.]))
            elif case=="offset":
                cap["center"] += .25*cap["basis"][:,0]
            elif case=="blind":
                wall = wall[(wall[:,2]<1.86)|(wall[:,2]>1.93)]
            elif case=="ring":
                disk = disk[np.linalg.norm(disk[:,:2],axis=1)>.85]
            elif case=="duplicate":
                objects.append(dict(cap,id=3))
            elif case=="edge":
                disk = disk[disk[:,0]<0]
            elif case=="partial":
                o["sweep"] = np.pi
            inspect(objects,world(np.vstack((wall,disk))))
            self.assertNotIn("topCheck",o,case)
            self.assertFalse(is_panel(cap),case)

    def test_no_disk_across_a_hole(self):
        o,cap,wall,disk,world = setup()
        disk = disk[np.linalg.norm(disk[:,:2],axis=1)>.25]
        inspect([o,cap],world(np.vstack((wall,disk))))
        self.assertIn("topCheck",o)
        self.assertNotIn("disk",cap)

    def test_growth_requires_two_views_and_stops_at_gap(self):
        t,z = np.meshgrid(np.arange(.03,6.,.08),np.arange(.905,1.4,.01))
        keep = (z<1.10)|(z>1.20)
        t,z = t[keep],z[keep]
        err = np.zeros(len(t))
        sources = np.arange(len(t))%2
        self.assertEqual(extension(z,t,err,sources*0,6.,1.),0.)
        self.assertAlmostEqual(extension(z,t,err,sources,6.,1.),.095,places=3)
        self.assertEqual(extension(z,t/4,err,sources,6.,1.),0.)
