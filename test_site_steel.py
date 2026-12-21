import unittest

import numpy as np

from site_steel import check_section, confirmed_members, flange_conflict, supported, validate_merged
from site_tiles import merge


def section():
    t,v = np.meshgrid(np.linspace(-.98,.98,80),np.linspace(-.18,.18,25))
    x,z = v.ravel(),t.ravel()
    return np.vstack([np.c_[0*x,x,z],np.c_[x,0*x-.2,z],np.c_[x,0*x+.2,z]])


def member(points):
    return dict(type="column",profile="I",basis=np.eye(3),axis=np.array([0.,0.,1.]),
                center=np.zeros(3),size=np.array([.36,.4,2.]),length=2.,support=500,
                residual=.002,method="geometry",blocks=[],station="A",_reserve={"A":points})


class DenseSteel(unittest.TestCase):
    def test_three_faces(self):
        p = section()
        o = member(p)
        test = check_section(o,p)
        self.assertEqual(test["common"],8)
        self.assertTrue(supported(test))
        self.assertFalse(supported(check_section(o,p[p[:,1]<.19])))
        self.assertFalse(supported(check_section(o,p[p[:,2]>.5])))
        self.assertFalse(supported(check_section(o,p[:0])))

    def test_partial_web_requires_supported_peer(self):
        p = section()
        good = check_section(member(p),p)
        bad = check_section(member(p),p[:0])
        a = dict(method="repeated-flange",id=1,peerIds=[2],heldOut=good)
        b = dict(method="repeated-flange",id=2,peerIds=[1],heldOut=bad)
        self.assertEqual(confirmed_members([a,b]),[])
        b["heldOut"] = good
        self.assertEqual(confirmed_members([a,b]),[a,b])

    def test_width_requires_both_wings(self):
        p = section()
        a = member(p)
        b = dict(a,length=1.5,size=np.array([.24,.4,1.5]),blocks=["+0/+1"])
        del b["_reserve"],b["station"]
        parts,stats = merge([a,b])
        self.assertEqual(stats["merged"],1)
        self.assertEqual(parts[0]["size"][0],.36)
        self.assertEqual(parts[0]["blocks"],["+0/+1"])
        self.assertEqual(len(merge([member(p[p[:,0]<.10]),b])[0]),2)
        b["center"] = np.array([0.,0.,.5])
        self.assertEqual(len(merge([a,b])[0]),2)

    def test_station_observations_count_once(self):
        p = section()
        a = member(p)
        parts,_ = merge([a,dict(a)])
        meta = {"denseSteel":{}}
        validate_merged(parts,meta)
        self.assertEqual(meta["denseSteel"],{"passed":1,"final":1})
        self.assertNotIn("_reserve",parts[0])
        self.assertEqual(parts[0]["steelCheck"]["points"],check_section(a,p)["points"])
        self.assertLessEqual(len(parts[0]["steelCheck"]["plotMM"]),600)

    def test_real_pipe_at_corner(self):
        p = section()
        pipe = dict(axis=np.array([0.,0.,1.]),center=np.array([.05,.15,0.]),radius=.05,length=1.8)
        self.assertTrue(flange_conflict(pipe,member(p)))
        angle = np.linspace(0.,2*np.pi*20,3000)
        ring = np.c_[.05+.05*np.cos(angle),.15+.05*np.sin(angle),np.linspace(-.9,.9,len(angle))]
        self.assertFalse(flange_conflict(pipe,member(np.vstack([p,ring]))))
