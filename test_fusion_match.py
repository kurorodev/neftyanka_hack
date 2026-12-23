"""Cross-check automatic scan alignment against known poses and ambiguous geometry."""
import io
import unittest

import numpy as np

from fusion_match import align, evaluate, measured_axes, rotation
from scan_fusion import sample_frame
import track2
from test_track2 import plan


class MatchTests(unittest.TestCase):
    def test_blind_alignment_and_new_run(self):
        scene = track2.model(track2.drawing((track2.UI.parent / "drawings/KU02.dxf").read_bytes()))
        xyz = track2.registration_example()
        cloud = np.loadtxt(io.BytesIO(xyz))
        points, rows, pose, candidates = evaluate(scene, cloud, dict(auto=True))
        self.assertAlmostEqual(pose["yawDegrees"], -23, delta=.02)
        expected = (cloud-[8475., 5087., 27.])@rotation(23)
        self.assertLess(np.percentile(np.linalg.norm(points-expected, axis=1), 95), .01)
        self.assertGreaterEqual(len(pose["matches"]), 6)
        self.assertEqual(sum(r["valid"] for r in rows), 86)
        pipe, = candidates
        self.assertEqual(pipe["type"], "pipe")
        np.testing.assert_allclose(pipe["center"], [11.6, 3.5, 5.3], atol=.01)
        self.assertAlmostEqual(pipe["radius"], .125, delta=.002)
        self.assertEqual(len(scene["objects"]), 455)

    def test_duplicate_layout_and_parallel_runs_rejected(self):
        scene = track2.model(plan())
        points = np.loadtxt(io.BytesIO(track2.sample_cloud()))
        pipes = [o for o in scene["objects"] if o["type"] == "pipe"]
        with self.assertRaisesRegex(ValueError, "не подтверждена"):
            align(scene, measured_axes(points, pipes), points, np.zeros(3))
        base = track2.model(track2.drawing((track2.UI.parent / "drawings/KU02.dxf").read_bytes()))
        pipes = [o for o in base["objects"] if o["type"] == "pipe"]
        twin = [dict(o, id=o["id"]+1000, center=np.array(o["center"])+[50., 0, 0]) for o in pipes]
        with self.assertRaisesRegex(ValueError, "несколько"):
            align(dict(objects=pipes+twin), measured_axes(points, pipes), points, np.zeros(3))

    def test_station_steel_and_manual_selection(self):
        scene = track2.model(plan())
        steel = [o for o in scene["objects"] if o["type"] != "pipe"]
        beam = next(o for o in steel if o["type"] == "beam")
        # A new beam sits well above the design. Keep the synthetic deviations on other members.
        new = dict(beam, id=900, center=(np.array(beam["center"])+[0., 0., 2.]).tolist())
        inferred = dict(new, id=901, inferred=True)
        cloud = sample_frame(dict(objects=steel+[new]))
        options = dict(seeds=steel+[new, inferred], accepted=[], toleranceMM=20, name="frame")
        _, _, _, candidates = evaluate(scene, cloud, options)
        self.assertEqual([o["id"] for o in candidates], ["S900"])
        buf = io.StringIO()
        np.savetxt(buf, cloud)
        options["xyz"] = buf.getvalue()
        original = track2.fused_scene(scene, options)
        self.assertEqual(len(original["objects"]), len(scene["objects"]))
        result = track2.fused_scene(scene, dict(options, additions=["S900"]))
        self.assertEqual(result["objects"][-1]["method"], "scan-addition")
        with self.assertRaisesRegex(ValueError, "не подтверждён"):
            track2.fused_scene(scene, dict(options, additions=["S901"]))

    def test_sparse_seeds_require_additional_surface_evidence(self):
        scene = track2.model(track2.drawing((track2.UI.parent / "drawings/KU02.dxf").read_bytes()))
        pipes = [o for o in scene["objects"] if o["type"] == "pipe"]
        seeds = [dict(o, center=(np.array(o["center"])+[70., 30., 5.]).tolist()) for o in pipes[:2]]
        cloud = np.loadtxt(io.BytesIO(track2.platform_cloud()))+[70., 30., 5.]
        _, _, pose, _ = evaluate(dict(objects=pipes), cloud, dict(auto=True, seeds=seeds))
        self.assertEqual(pose["method"], "surface")
        self.assertGreaterEqual(len(pose["matches"]), 8)
        with self.assertRaises(ValueError):
            evaluate(dict(objects=pipes), cloud[:3840], dict(auto=True, seeds=seeds))

    def test_no_evidence_no_pose(self):
        scene = track2.model(track2.drawing((track2.UI.parent / "drawings/KU02.dxf").read_bytes()))
        cloud = np.zeros((400, 3))
        pipes = [o for o in scene["objects"] if o["type"] == "pipe"]
        with self.assertRaisesRegex(ValueError, "не подтверждена"):
            evaluate(scene, cloud, dict(auto=True, seeds=pipes))
