import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from steel_gaps import intervals, inspect


def member(i,z):
    basis = Rotation.from_euler("z",.31).as_matrix()
    return dict(id=i,type="column",columnGroup="C1",profile="I",method="geometry",
                axis=basis[:,2],basis=basis,center=np.array([0.,0.,z]),
                size=np.array([.32,.36,1.]),length=1.)


def series():
    a,b = member(1,-1.1),member(2,1.1)
    z = np.arange(-.598,.6,.007)
    t = np.linspace(-.15,.15,18)
    z,t = np.meshgrid(z,t)
    x,z = t.ravel(),z.ravel()
    web = np.column_stack((x*0,x,z))
    flange = np.column_stack((x,x*0+.18,z))
    cloud = np.vstack([web,flange,flange-[0,.36,0]]) @ a["basis"].T
    return [a,b],cloud


class GapTests(unittest.TestCase):
    def test_partial_run_and_blind_gap(self):
        members,p = series()
        gaps = list(intervals(members))
        visible = p[abs(p[:,2])>.14]
        inspect(members,p[:0],gaps,visible,"test")
        self.assertEqual(gaps[0]["pieces"],[3,4])
        left,right = members[-2:]
        self.assertLess(left["center"][2]+left["length"]/2,-.14)
        self.assertGreater(right["center"][2]-right["length"]/2,.14)
        self.assertEqual(left["templateIds"],[1,2])
        self.assertEqual(right["contextStation"],"test")

    def test_full_and_unobserved(self):
        for case in ("all","missing","offset","empty","sliver"):
            members,p = series()
            if case=="missing":
                p=p[:len(p)*2//3]
            elif case=="offset":
                members[1]["center"][0]+=.04
            elif case=="empty":
                p=p[:0]
            elif case=="sliver":
                p=p[abs(p[:,2])<.08]
            gaps=list(intervals(members))
            inspect(members,p,gaps)
            self.assertEqual(len(members),3 if case=="all" else 2,case)
            if case=="all":
                self.assertAlmostEqual(members[2]["length"],1.2,delta=.015)

    def test_blocker_and_parallel_member(self):
        members,_ = series()
        self.assertEqual([g['ids'] for g in intervals(members+[member(3,0.)])],[[1,3],[3,2]])
        members[1]["center"][1]+=.15
        self.assertEqual(list(intervals(members)),[])
