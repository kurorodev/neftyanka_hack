import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from repeated_steel import SteelSample, measured_run
from profiles import fit_profile


def reach(z=0., shift=0., seed=42):
    rng = np.random.default_rng(seed)
    n = 1900
    along = rng.uniform(-1.25,1.25,n)
    # Back half of the web is occluded. Both flanges have measured wings.
    web = np.column_stack((np.zeros(n),rng.uniform(.01,.17,n),along))
    sides = [np.column_stack((rng.uniform(-.20,.20,n),np.full(n,y),along)) for y in (-.20,.20)]
    cloud = np.vstack([web,*sides])+rng.normal(0,.001,(n*3,3))+[shift,0,z]
    face = dict(center=np.array([shift,-.2,z]),size=np.array([.395,0.,2.46]),residual=.001)
    return cloud,face


def detect(parts):
    basis = Rotation.from_euler("z",.65).as_matrix()
    sample = SteelSample()
    for points,face in parts:
        face["center"] = basis @ face["center"]
        sample.add(points)
    objects = []
    sample.complete(objects,[face for _,face in parts],basis)
    return objects


class RepeatTests(unittest.TestCase):
    def test_partial_web_repeated_with_gap(self):
        points,face = reach()
        self.assertIsNone(fit_profile(points,.35,2.5))
        a,b = detect([(points,face),reach(3.2,seed=43)])
        self.assertEqual(a["peerIds"],[b["id"]])
        self.assertEqual(b["peerIds"],[a["id"]])
        self.assertEqual(a["columnGroup"],b["columnGroup"])
        self.assertGreater(abs(a["center"][2]-b["center"][2])-(a["length"]+b["length"])/2,.6)
        for obj in (a,b):
            self.assertEqual(obj["type"],"column")
            self.assertAlmostEqual(np.linalg.det(obj["basis"]),1.)
            np.testing.assert_allclose(obj["size"][:2],[.4,.4],atol=.015)
            self.assertTrue(.25<obj["webSpan"]<.5)

    def test_isolated_duplicate_and_parallel(self):
        self.assertFalse(detect([reach()]))
        self.assertFalse(detect([reach(),reach()]))
        self.assertFalse(detect([reach(),reach(3.2,.15)]))
        self.assertFalse(detect([reach(),reach(8.)]))

    def test_no_web_or_missing_middle(self):
        p,f = reach()
        q,g = reach(3.2)
        self.assertFalse(detect([(p[1900:],f),(q[1900:],g)]))
        self.assertIsNone(measured_run(p[abs(p[:,2])>.25],.4,.4,2.5))

    def test_voxel_sampling_is_bounded_and_batch_independent(self):
        xyz = np.random.default_rng(42).normal(size=(2000,3))
        samples = []
        for n in (1,13):
            sampler = SteelSample(limit=200)
            for batch in np.array_split(xyz,n):
                sampler.add(batch)
            sampler.reduce()
            self.assertEqual(sampler.rows,200)
            key,points = sampler.parts[0]
            samples.append(points[np.argsort(key)])
        np.testing.assert_array_equal(*samples)
