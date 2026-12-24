import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from flanges import candidates, pair, recover, csv_fields
from semantics import assign


def pipes():
    return [dict(type="pipe",id=i,axis=np.array([0.,0.,-side]),radius=.08,length=1.5,
                 center=np.array([0.,0.,side*1.03]),method="test",support=100,residual=.001)
            for i,side in enumerate((-1,1),1)]


def fixture(faces=True, clutter=False):
    rng = np.random.default_rng(42)
    rows = []
    def add(r,z,n,span=1.35):
        t = rng.uniform(-span,span,n)+np.pi
        rows.append(np.column_stack([r*np.cos(t),r*np.sin(t),z]))
    for side in (-1,1):
        add(.08,side*rng.uniform(.24,1.8,12000),12000,2.4)
        add(.09,side*rng.uniform(.08,.18,1000),1000)
        add(.15,side*rng.uniform(.18,.24,1800),1800)
        if faces:
            for z in (.18,.24):
                add(rng.uniform(.09,.15,1200),side*np.full(1200,z),1200)
        if clutter:
            add(rng.uniform(.165,.19,2200),side*rng.uniform(.18,.24,2200),2200)
    pts = np.vstack(rows)
    return pts+rng.normal(0,.0008,pts.shape)


class FlangeTests(unittest.TestCase):
    def test_paired_ends_and_partial_arc(self):
        objects = pipes()
        pts = fixture()
        report = recover(objects,np.zeros(3),points=pts)
        self.assertEqual(report["added"],2)
        left,right = objects[-2:]
        self.assertEqual(csv_fields(left),[4,"1, 2","input","","","",""])
        for o in (left,right):
            self.assertAlmostEqual(o["radius"],.15,delta=.003)
            self.assertAlmostEqual(o["length"],.06,delta=.006)
            self.assertAlmostEqual(o["sweep"],2.7,delta=.2)
            self.assertNotIn("pipeIds",o)
        # The unscanned back must not claim any points.
        ids,_,_ = assign(np.array([[-.15,0,-.21],[.15,0,-.21]]),objects,np.eye(3))
        self.assertEqual(ids.tolist(),[3,0])
        self.assertIsNone(recover(objects,np.zeros(3),points=pts))

    def test_raw_points_with_a_merged_run(self):
        from scan_to_bim import reconstruct_local
        pts = fixture()
        scene,_ = reconstruct_local("rims",pts,np.zeros(3))
        objects = scene["objects"]
        report = recover(objects,np.zeros(3),points=pts)
        self.assertEqual(report["added"],2)
        self.assertEqual(len([o for o in objects if o["type"]=="pipe"]),2)
        self.assertLess(max(o["length"] for o in objects),1.6)
        self.assertEqual(objects[-1]["rimCheck"]["pipes"],[1,2])

    def test_keep_continuous_and_attached_runs(self):
        run = dict(pipes()[0],length=3.56,center=np.zeros(3))
        pts = fixture()
        middle = np.column_stack([np.full(500,.08),np.zeros(500),np.linspace(-.24,.24,500)])
        self.assertIsNone(recover([run],np.zeros(3),points=np.vstack((pts,middle))))
        self.assertIsNone(recover([dict(run,contacts=[dict(end=1)])],np.zeros(3),points=pts))
        self.assertEqual(run["length"],3.56)

    def test_reject_one_rim_missing_faces_and_wide_shelves(self):
        pts = fixture()
        for cloud in (pts[pts[:,2]<.15],fixture(False),fixture(clutter=True)):
            self.assertEqual(recover(pipes(),np.zeros(3),points=cloud)["added"],0)

    def test_witness_must_observe_both_rims(self):
        pts = fixture()
        g = next(candidates(pipes()))
        self.assertIsNone(pair(g,{"A":pts[pts[:,2]<0],"B":pts[pts[:,2]>0]}))
        left,_ = pair(g,{"A":pts[pts[:,2]<0],"B":pts})
        self.assertEqual(left["stationsSeen"],["B"])

    def test_reserved_and_ambiguous(self):
        objects = pipes()
        pts = fixture()
        self.assertIsNone(recover(objects+[dict(type="bend",id=3,pipeIds=[2],ends=[1])],
                                  np.zeros(3),points=pts))
        objects.append(dict(objects[1],id=3))
        self.assertEqual(recover(objects,np.zeros(3),points=pts)["ambiguous"],2)
        self.assertEqual(len(objects),3)

    @unittest.skipUnless(importlib.util.find_spec("ifcopenshell"),"Requires IFC export")
    def test_ifc_group_without_ports(self):
        import ifcopenshell
        from ifc_export import export
        objects = pipes()
        recover(objects,np.zeros(3),points=fixture())
        scene = dict(name="rims",units="m",origin=[3.,4.,5.],objects=objects)
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/"rims.ifc"
            export(json.loads(json.dumps(scene,default=lambda v:v.tolist())),target)
            model = ifcopenshell.open(str(target))
            self.assertFalse(model.by_type("IfcDistributionPort"))
            group, = model.by_type("IfcGroup")
            self.assertEqual({e.Tag for e in group.IsGroupedBy[0].RelatedObjects},{"3","4"})
            self.assertEqual(len(model.by_type("IfcSurfaceOfLinearExtrusion")),2)
