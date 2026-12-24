import unittest

import numpy as np
from scipy.spatial import cKDTree

from equipment import inspect, pipe_contacts
from sample_vessel import points
from scan_to_bim import reconstruct_local
from site_tiles import merge


def members():
    shell = dict(type="shell",id=3,axis=np.array([1.,0.,0.]),center=np.array([10.,20.,2.]),
                 length=5.9,radius=1.2,startDir=np.array([0.,np.cos(1.25),-np.sin(1.25)]),
                 sweep=2.5,orientation="horizontal")
    pipe = dict(type="pipe",id=1,axis=np.array([0.,1.,0.]),center=np.array([10.,22.73,2.]),
                length=2.94,radius=.14)
    return shell,pipe


class VesselTests(unittest.TestCase):
    def test_rotated_raw_cloud(self):
        p = points()
        scene,_ = reconstruct_local("test",p,np.zeros(3),planes=True)
        self.assertCountEqual([o["type"] for o in scene["objects"]],["pipe","shell"])
        pipe,o = sorted(scene["objects"],key=lambda x:x["type"])
        self.assertEqual(o["orientation"],"horizontal")
        self.assertAlmostEqual(o["radius"],1.2,delta=.005)
        self.assertAlmostEqual(o["length"],5.9,delta=.10)
        before = pipe["length"]
        remote = pipe["center"]+pipe["axis"]*before/2
        for _ in range(2):
            inspect([pipe,o],p)
            self.assertNotIn("topCheck",o)
            preview = np.asarray(o["shellCheck"]["pointsMM"])*.001
            self.assertLessEqual(len(preview),5000)
            self.assertGreater((preview@pipe["axis"]).max(),4.)
            self.assertEqual(o["contacts"][0]["id"],pipe["id"])
            self.assertEqual(pipe["contacts"][0]["id"],o["id"])
            self.assertEqual(pipe["contacts"][0]["sectors"],8)
            self.assertGreater(pipe["length"],before)
            np.testing.assert_allclose(remote,pipe["center"]+pipe["axis"]*pipe["length"]/2)
            v = pipe["center"]-pipe["axis"]*pipe["length"]/2-o["center"]
            self.assertAlmostEqual(np.linalg.norm(np.cross(v,o["axis"])),o["radius"],places=7)

    def test_no_extension_across_empty_strips_or_missing_wall(self):
        p = points(yaw=0.)
        for scan in (points(gap=.045,yaw=0.),p[p[:,1]>21.21],p[p[:,1]<21.21]):
            o,pipe = members()
            inspect([pipe,o],scan)
            self.assertNotIn("contacts",pipe)
            self.assertEqual(pipe["length"],2.94)

    def test_vertical_positive_end(self):
        o,pipe = members()
        rot = np.array([[0.,0.,-1.],[0.,1.,0.],[1.,0.,0.]])
        for item in (o,pipe):
            for field in ("center","axis"):
                item[field] = rot@item[field]
        o["startDir"] = rot@o["startDir"]
        o.pop("orientation")
        pipe["axis"] *= -1
        inspect([o,pipe],points(yaw=0.)@rot.T)
        self.assertEqual(pipe["contacts"][0]["end"],1)
        self.assertAlmostEqual(pipe["length"],3.)

    def test_occupied_ambiguous_and_hidden(self):
        p = points(yaw=0.)
        tree = cKDTree(p)
        for reason in ("busy","duplicate","blind","off_axis","outside"):
            o,pipe = members()
            shells = [o]
            parts = [pipe,o]
            if reason=="busy":
                parts.append(dict(type="bend",pipeIds=[1,4],ends=[-1,1]))
            if reason=="duplicate":
                shells.append(dict(o,id=5))
            if reason=="blind":
                o["sweep"] = .9
            if reason=="off_axis":
                pipe["axis"] = np.array([1.,0.,0.])
            if reason=="outside":
                o["center"][0] += 4.
            pipe_contacts(parts,shells,p,tree)
            self.assertNotIn("contacts",pipe,reason)

    def test_reverse_axis_merge(self):
        o,_ = members()
        o.update(support=1200,residual=.002,blocks=["a"])
        other = dict(o,axis=-o["axis"],startDir=o["startDir"]*[1,1,-1],blocks=["b"])
        self.assertEqual(len(merge([o,other])[0]),1)
        other["startDir"] = o["startDir"]
        self.assertEqual(len(merge([o,other])[0]),2)
