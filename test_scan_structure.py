import unittest

import numpy as np
from scan_structure import (member, connected, join_ends, pipe_runs, seat_columns,
                            enclosures, structure)


class StructureTests(unittest.TestCase):
    def frame(self):
        return [member("support",2,[x,0,1.5],[.2,.2,3.]) for x in (0,3)]+[
            member("girder",0,[1.5,0,2.9],[3.,.2,.2])]

    def test_islands_and_corner_contacts_excluded(self):
        frame = self.frame()
        far = member("support",2,[7.,0.,1.5],[.2,.2,3.])
        corner = member("girder",0,[4.1,.2,3.1],[2.,.2,.2])
        group,n = connected(frame+[far,corner])
        self.assertEqual(len(group),3)
        self.assertEqual(n,2)

    def test_pipe_contact_requires_real_radius(self):
        frame = self.frame()
        # Its bounding box reaches the girder, the circular section misses it.
        tube = member("pipe",0,[1.5,.19,3.09],[2.,.2,.2],radius=.1)
        self.assertEqual(len(connected(frame+[tube])[0]),3)
        tube["c"][2] -= .07
        self.assertEqual(len(connected(frame+[tube])[0]),4)

    def test_no_long_extensions_to_unrelated_supports(self):
        frame = self.frame()
        frame[2]["s"][0] = 2.4
        join_ends(frame)
        self.assertEqual(len(connected(frame)[0]),3)
        frame[2]["s"][0] = 1.
        join_ends(frame)
        self.assertIsNone(connected(frame))
        self.assertAlmostEqual(frame[2]["s"][0],1.)

    def test_feet_require_a_local_plate(self):
        frame = self.frame()
        slabs = [member("deck",2,[0.,0.,-.25],[1.,1.,.1])]
        pads = seat_columns(frame,slabs)
        self.assertEqual(len(pads),1)
        self.assertAlmostEqual(frame[1]["c"][2],1.5)
        self.assertEqual(len(connected(frame+slabs+pads)[0]),5)

    def test_pipe_extension_stops_at_missing_band(self):
        o = dict(id=1,type="pipe",center=np.zeros(3),length=1.,axis=[0.,0.,1.],radius=.12)
        z,t = np.meshgrid(np.r_[np.arange(-.5,2.,.03),np.arange(5.,7.,.03)],np.arange(-1.,1.,.1))
        cloud = np.c_[.12*np.cos(t.ravel()),.12*np.sin(t.ravel()),z.ravel()]
        run, = pipe_runs(cloud,np.eye(3),[o])
        self.assertAlmostEqual(run["s"][2],2.5)
        self.assertEqual(o["length"],1.)
        np.testing.assert_array_equal(o["center"],np.zeros(3))

    def test_closure_only_at_observed_arc(self):
        shell = dict(id=1,type="shell",center=np.zeros(3),axis=np.array([0.,0.,1.]),
                     startDir=[1.,0.,0.],radius=1.,sweep=1.8,length=2.)
        far = member("deck",2,[-1.55,0,0],[1.,1.,.1])
        near = member("deck",2,[1.55,0,0],[1.,1.,.1])
        self.assertFalse(list(enclosures([shell],None,np.eye(3),[far])))
        item, = enclosures([shell],None,np.eye(3),[near])
        self.assertEqual(item["role"],"vessel")
        self.assertGreater(near["s"][0],1.)

    def test_single_floor_has_no_automatic_frame(self):
        q = np.random.default_rng(99).uniform([0,0,0],[6,6,0],(50000,3))
        self.assertIsNone(structure(q,np.eye(3),[]))
