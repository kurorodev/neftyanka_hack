import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from housing import mesh, profile
from semantics import CLASSES, assign
from test_flanges import fixture,pipes
from flanges import recover
import numpy as np

def bulge():
    rng = np.random.default_rng(970)
    z = rng.uniform(-.08,.08,4000)
    angle = np.pi+rng.uniform(-1.35,1.35,len(z))
    radius = .09+.035*np.cos(np.pi*z/.16)**2
    pts = np.column_stack([radius*np.cos(angle),radius*np.sin(angle),z])
    return np.vstack([fixture(),pts+rng.normal(0,.0007,pts.shape)])


class HousingTests(unittest.TestCase):
    def test_from_raw_cloud_without_duplicate_run(self):
        from scan_to_bim import reconstruct_local
        pts = bulge()
        scene,_ = reconstruct_local("housing",pts,np.zeros(3))
        parts = scene["objects"]
        report = recover(parts,np.zeros(3),points=pts)
        self.assertEqual(report["housings"],1)
        self.assertEqual(len([o for o in parts if o["type"]=="pipe"]),2)
        self.assertFalse(any(o["type"]=="pipe" and o["length"]>2 for o in parts))

    def test_keep_separate_and_independently_measured_sections(self):
        from scan_to_bim import competing_sections
        strong = dict(pipes()[0],support=500,residual=.001)
        weak = dict(strong,support=150,radius=.12,residual=.002)
        weak["center"] = strong["center"]+np.array([.04,0.,0.])
        cross = np.eye(3)[:,:2]
        t = np.linspace(0,2*np.pi,150)
        circle = np.c_[np.cos(t),np.sin(t)]
        def counts(obj,section):
            evidence = {id(strong):(.08*circle,cross),id(obj):(section,cross)}
            return len(competing_sections([obj,strong],evidence))
        self.assertEqual(counts(weak,.12*circle+[.04,0]),2)
        # A narrow arc on the inner tangent can be mistaken for a second pipe.
        t = np.linspace(-.4,.4,150)
        shared = -.08*np.c_[np.cos(t),np.sin(t)]
        self.assertEqual(counts(weak,shared),1)
        self.assertEqual(counts(dict(weak,center=weak["center"]+[0,0,2]),shared),2)
        self.assertEqual(counts(dict(weak,center=weak["center"]+[.16,0,0]),shared),2)

    def test_partial_surface_and_labels(self):
        parts = pipes()
        report = recover(parts,np.zeros(3),points=bulge())
        self.assertEqual(report["housings"],1)
        body = parts[-1]
        self.assertAlmostEqual(body["length"],.36,delta=.006)
        self.assertAlmostEqual(body["radius"],.125,delta=.003)
        self.assertTrue(all(body["steps"]))
        check = body["bodyCheck"]
        self.assertEqual(check["rims"],[3,4])
        self.assertEqual(sum(check["bands"]),check["within"])
        self.assertGreater(check["within"],.9*check["tested"])
        self.assertLess(check["median"],.002)
        self.assertTrue(all(p["rimCheck"]["housing"]==body["id"] for p in parts[2:4]))
        ids,labels,_ = assign(np.array([[-.125,0.,0.],[.125,0.,0.],[-.12,0.,.18]]),parts,np.eye(3))
        self.assertEqual(ids.tolist(),[5,0,5])
        self.assertEqual(labels[0],CLASSES.index("housing"))
        self.assertIsNone(recover(parts,np.zeros(3),points=bulge()))

    def test_missing_bulge_and_cut_out_section(self):
        raw = bulge()
        straight = raw.copy()
        center = abs(raw[:,2])<.08
        straight[center,:2] *= .09/np.linalg.norm(raw[center,:2],axis=1)[:,None]
        for points in (fixture(),straight,raw[abs(raw[:,2]-.04)>.023]):
            parts = pipes()
            report = recover(parts,np.zeros(3),points=points)
            self.assertEqual(report["added"],2)
            self.assertEqual(report["housings"],0)
            self.assertNotIn("housing",parts[-1]["rimCheck"])

    def test_orientation_and_unsupported_face(self):
        raw = bulge()
        r = np.hypot(*raw[:,:2].T)
        raw = raw[~((abs(raw[:,2]-.18)<.01)&(r>.098)&(r<.144))]
        parts = pipes()
        rotation = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
        for p in parts:
            p["center"] = p["center"]@rotation
            p["axis"] = p["axis"]@rotation
        recover(parts,np.zeros(3),points=raw@rotation)
        body = parts[-1]
        self.assertEqual(body["type"],"housing")
        self.assertIsNone(body["steps"][1])
        self.assertIsNotNone(body["steps"][0])
        self.assertEqual(len(profile(body)),len(body["meridian"])+1)
        with self.assertRaises(ValueError):
            mesh(dict(body,meridian=body["meridian"][::-1]))

    @unittest.skipUnless(importlib.util.find_spec("ifcopenshell"),"Requires IFC export")
    def test_open_ifc_with_rims_and_no_ports(self):
        import ifcopenshell
        from ifc_export import export
        parts = pipes()
        recover(parts,np.zeros(3),points=bulge())
        scene = dict(name="housing",units="m",origin=[1.,2.,3.],objects=parts)
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/"result.ifc"
            export(json.loads(json.dumps(scene,default=lambda v:v.tolist())),target)
            model = ifcopenshell.open(str(target))
            group, = model.by_type("IfcGroup")
            self.assertEqual({e.Tag for e in group.IsGroupedBy[0].RelatedObjects},{"3","4","5"})
            self.assertFalse(model.by_type("IfcDistributionPort"))
            body, = (e for e in model.by_type("IfcBuildingElementProxy") if e.Tag=="5")
            shape,reference = body.Representation.Representations
            self.assertFalse(shape.Items[0].Closed)
            self.assertEqual(reference.RepresentationType,"Curve3D")
