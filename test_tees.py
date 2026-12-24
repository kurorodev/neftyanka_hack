import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from tees import recover
from semantics import assign, CLASSES

import numpy as np
def fixture():
    rng=np.random.default_rng(42)
    a=rng.uniform(-np.pi,np.pi,18000)
    run=np.c_[.12*np.cos(a),.12*np.sin(a),rng.uniform(-1.5,1.5,len(a))]
    through=run[(run[:,0]<=0)|(np.hypot(run[:,1],run[:,2])>.08)]
    a=rng.uniform(-np.pi,np.pi,10000)
    y=.08*np.cos(a)
    x=rng.uniform(np.sqrt(.12**2-y*y),1.25)
    side=np.c_[x,y,.08*np.sin(a)]
    return through,side

def parts():
    return [dict(type="pipe",id=2,axis=np.array([0.,0.,1.]),radius=.12,length=3.,center=np.zeros(3)),
            dict(type="pipe",id=3,axis=np.array([1.,0.,0.]),radius=.08,length=1.1,center=np.array([.70,0.,0.]))]


class TeeTests(unittest.TestCase):
    def test_branch_from_raw_xyz(self):
        from scan_to_bim import reconstruct_local
        pts=np.vstack(fixture())
        pts+=np.random.default_rng(13).normal(0,.001,pts.shape)
        scene,_=reconstruct_local("tee",pts,np.zeros(3))
        objects=scene["objects"]
        report=recover(objects,np.zeros(3),points=pts)
        self.assertEqual(report["added"],1)
        tee=objects[-1]
        self.assertEqual(tee["type"],"tee")
        self.assertAlmostEqual(tee["radius"],.12,delta=.003)
        self.assertAlmostEqual(tee["branchRadius"],.08,delta=.003)
        self.assertEqual(len(set(tee["pipeIds"])),3)
        ids,labels,_=assign(pts,objects,np.eye(3))
        self.assertGreater((ids==tee["id"]).sum(),1000)
        self.assertTrue((labels[ids==tee["id"]]==CLASSES.index("tee")).all())

    def test_keep_remote_ports(self):
        objects=parts()
        previous=dict(id=7,type="bend",pipeIds=[2,10],ends=[1,1])
        objects.append(previous)
        recover(objects,np.zeros(3),points=np.vstack(fixture()))
        main,branch,_,other,tee=objects
        self.assertEqual(previous["pipeIds"],[other["id"],10])
        self.assertEqual(tee["ends"],[1,-1,-1])
        for pipe,end,point in [(main,-1,[0,0,-1.5]),(other,1,[0,0,1.5]),(branch,1,[1.25,0,0])]:
            np.testing.assert_allclose(pipe["center"]+pipe["axis"]*pipe["length"]*end/2,point)
        self.assertIsNone(recover(objects,np.zeros(3),points=np.vstack(fixture())))

    def test_reject_cross_cap_gap_and_missing_arm(self):
        run,side=fixture()
        cap=np.tile([.12,0.,0.],(50,1))
        cap[:,1]=np.linspace(-.04,.04,len(cap))
        for pts in (np.vstack([run,side,side*[-1,1,1]]),
                    np.vstack([run,side,cap]),
                    np.vstack([run,side[side[:,0]>.19]]),
                    np.vstack([run[run[:,2]>0],side])):
            objects=parts()
            report=recover(objects,np.zeros(3),points=pts)
            self.assertEqual(report["added"],0)
            self.assertEqual(len(objects),2)

    def test_reserved_and_ambiguous(self):
        pts=np.vstack(fixture())
        objects=parts()
        objects[1]["contacts"]=[dict(end=-1,id=5)]
        self.assertIsNone(recover(objects,np.zeros(3),points=pts))
        objects=parts()
        objects.append(dict(objects[1],id=4))
        report=recover(objects,np.zeros(3),points=pts)
        self.assertEqual(report["ambiguous"],2)
        self.assertEqual(len(objects),3)

    @unittest.skipUnless(importlib.util.find_spec("ifcopenshell"),"Requires IFC export")
    def test_ifc_junction(self):
        import ifcopenshell
        from ifc_export import export
        objects=parts()
        for o in objects:
            o.update(support=300,residual=.001,method="geometry")
        recover(objects,np.zeros(3),points=np.vstack(fixture()))
        scene=dict(name="tee",units="m",origin=[5.,6.,7.],objects=objects,
                   tiling=dict(wallPairs=[dict(ids=[90,91])]))
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/"tee.ifc"
            export(json.loads(json.dumps(scene,default=lambda v:v.tolist())),target)
            f=ifcopenshell.open(str(target))
            fitting,=f.by_type("IfcPipeFitting")
            self.assertEqual(fitting.PredefinedType,"JUNCTION")
            self.assertEqual(len(f.by_type("IfcRelConnectsPorts")),3)
            self.assertEqual(len(f.by_type("IfcDistributionPort")),6)
            self.assertEqual(len(f.by_type("IfcBooleanResult")),1)
