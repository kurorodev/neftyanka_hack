import base64
import io
import json
import unittest
from zipfile import ZipFile

import numpy as np

from cloud_import import process
from scan_context import appearance, preview_points


class ImportTests(unittest.TestCase):
    def test_patch_encoding(self):
        points = np.array([(x*.05,y*.05,0.) for x in range(12) for y in range(12)])
        patch = np.frombuffer(base64.b64decode(appearance(points)),dtype=np.int8).reshape(-1,4)
        self.assertEqual(len(patch),len(points))
        self.assertTrue(np.all(np.abs(patch[:,2]) == 127))
        self.assertTrue(np.all((patch[:,3] > 0) & (patch[:,3] <= 120)))
        self.assertLessEqual(len(preview_points(np.empty((550000,3)))),250000)

    def test_plane_without_ifc(self):
        raw = "".join(f"{i%45*100} {i//45*100} 3000\n" for i in range(45**2)).encode()
        events = {}
        process(io.BytesIO(raw),len(raw),"xyz","mm",lambda stage,**msg: events.update({stage:msg}))
        self.assertEqual(list(events),["read","filter","preview","context","objects","export","pack","done"])
        last=events["done"]
        self.assertIsNone(last["ifc"])
        self.assertEqual(last["scene"]["origin"][2],3.)
        with ZipFile(io.BytesIO(base64.b64decode(last["archive"]))) as z:
            self.assertIsNone(z.testzip())
            run = json.loads(z.read("result.json"))["run"]
            seconds = run["processingSeconds"]
            self.assertGreaterEqual(seconds,0)
            self.assertLessEqual(seconds,run["elapsed"])
            self.assertEqual(last["scene"]["run"]["processingSeconds"],seconds)
            self.assertIn(f'"processingSeconds": {seconds}',z.read("result.html").decode())
            self.assertEqual(set(z.namelist()),{"result.html","result.csv","result.json","result.ply"})

    def test_short_transfer(self):
        with self.assertRaisesRegex(ValueError,"прервалась"):
            process(io.BytesIO(b"0 1 2"),50,"xyz","m",lambda *a,**kw: None)

    def test_synthetic_workshop(self):
        from sample_workshop import workshop
        from scan_to_bim import reconstruct_local
        from bends import connect
        from collections import Counter

        points = np.round(workshop(),4)
        origin = np.round(np.median(points,axis=0))
        scene, local = reconstruct_local("test", points-origin, origin)
        objects = [o for o in scene["objects"] if o["type"]!="member"]
        connect(objects,local)
        self.assertEqual(Counter(o["type"] for o in objects),
                         dict(beam=3,column=6,pipe=6,bend=3,shell=1))
        pipes = {o["id"]:o for o in objects if o["type"]=="pipe"}
        seen = []
        for obj in objects:
            if obj["type"]=="bend":
                a,b = (pipes[k] for k in obj["pipeIds"])
                self.assertAlmostEqual(a["radius"],b["radius"],delta=.002)
                self.assertAlmostEqual(obj["bendRadius"],.55,delta=.01)
                seen.extend(obj["pipeIds"])
        self.assertCountEqual(seen,pipes.keys())
        np.testing.assert_allclose(sorted(p["radius"] for p in pipes.values()),
                                   sorted([.17,.145,.12]*2),atol=.002)
