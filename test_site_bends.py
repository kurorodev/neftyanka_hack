import importlib.util
import json
import sys
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

import numpy as np

from site_bends import evaluate, recover, search_boxes, validate_arc
from test_bends import elbow, pipes


class DenseBendTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("ifcopenshell"), "Requires IFC export")
    def test_raw_file_misses_bend_in_overview(self):
        from types import SimpleNamespace
        import track1
        rng = np.random.default_rng(42)
        t = rng.uniform(-np.pi,np.pi,6000)
        p = np.c_[rng.uniform(.30,1.3,len(t)),.1*np.cos(t),.1*np.sin(t)]
        straight = np.vstack([p,p[:,[1,0,2]]])
        straight += rng.normal(0,.0007,straight.shape)
        # Uniform sampling in the first pass only sees the even rows.
        dense = np.empty((2*len(straight),3))
        dense[::2] = straight
        dense[1::2] = np.vstack([elbow(),straight[:9000]+rng.normal(0,.0007,(9000,3))])
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(cloud=Path(d)/"bend.xyz",units="m",station=None,
                                   align=None,out=Path(d)/"demo",ifc_python=sys.executable)
            np.savetxt(args.cloud,dense)
            with patch.object(track1,"LIMIT",len(straight)):
                track1.run(args)
            scene = json.loads(args.out.with_suffix(".json").read_text())
            self.assertEqual(scene["bendAudit"]["added"],1)
            o, = [o for o in scene["objects"] if o["type"]=="bend"]
            self.assertEqual(o["method"],"dense-arc")
            self.assertAlmostEqual(o["bendRadius"],.30,delta=.02)
            self.assertEqual(args.out.with_suffix(".ifc").read_text().count("IFCRELCONNECTSPORTS("),2)

    def test_file_mm_and_free_ends(self):
        parts = pipes()
        origin = np.array([3., 10., 4.])
        with tempfile.TemporaryDirectory() as directory:
            cloud = Path(directory)/"bend.xyz"
            np.savetxt(cloud, (elbow()+origin)*1000)
            report = recover(parts,origin,cloud=cloud,units="mm")
        self.assertEqual(report["added"],1)
        self.assertFalse(list(search_boxes(parts)))
        o = parts[-1]
        self.assertEqual(o["method"],"dense-arc")
        check = o["bendCheck"]
        self.assertEqual(check["witnesses"],["input"])
        self.assertEqual(sum(check["slices"]),check["within"])
        self.assertGreaterEqual(min(check["curved"]),3)
        self.assertLess(check["median"],.005)
        self.assertLess(max(check["portOffsets"]),1e-6)
        for p in parts[:2]:
            axis = np.array(p["axis"])
            np.testing.assert_allclose(p["center"]+axis*p["length"]/2,axis*1.2)
            self.assertAlmostEqual(p["length"],.9,delta=.005)

    def test_competing_ports_do_not_trim(self):
        parts = pipes()
        parts.append(dict(parts[1],id=3))
        with tempfile.TemporaryDirectory() as directory:
            cloud = Path(directory)/"bend.xyz"
            np.savetxt(cloud,elbow())
            report = recover(parts,np.zeros(3),cloud=cloud)
        self.assertEqual(report["decisions"]["ambiguous"],2)
        self.assertEqual(report["added"],0)
        self.assertEqual(parts[:2],pipes())

    def test_protect_prior_connections_and_reviews(self):
        for kind in ("contacts","gapReviews","bend"):
            parts = pipes()
            if kind=="contacts":
                parts[0][kind] = [dict(end=-1,id=4)]
            elif kind=="gapReviews":
                parts[0][kind] = [dict(pipeIds=[1,4],ends=[-1,1])]
            else:
                parts.append(dict(type="bend",pipeIds=[1,4],ends=[-1,1]))
            self.assertFalse(list(search_boxes(parts)),kind)

    def test_validation_cannot_reuse_fit_points(self):
        p = elbow()
        held = np.random.default_rng(42).random(len(p))<.2
        p[held] += 10.
        fit,reason = evaluate(*pipes(),{"S1":p})
        self.assertIsNone(fit)
        self.assertEqual(reason,"weakSupport")

    def test_incomplete_check_or_split_observations(self):
        p = elbow()
        result,_ = evaluate(*pipes(),{"S1":p})
        self.assertIsNotNone(result)
        o,_ = result
        self.assertIsNone(validate_arc(o,p[p[:,0]>.12]))
        # Neither half alone covers the full turn.
        fit,reason = evaluate(*pipes(),{"S1":p[p[:,0]>p[:,1]],"S2":p[p[:,0]<=p[:,1]]})
        self.assertIsNone(fit)
        self.assertEqual(reason,"noWitness")
