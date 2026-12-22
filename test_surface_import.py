from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from planar import is_panel, footprint_mask
from semantics import assign
from track1 import extend_surfaces, surface_points


def cloud():
    rng = np.random.default_rng(42)
    xy = rng.uniform(-2,2,(40000,2))
    xy = xy[(abs(xy)>.6).any(1)]
    return np.c_[xy,rng.normal(0,.001,len(xy))]


class SurfaceImportTests(unittest.TestCase):
    def test_candidate_does_not_veto_checked_floor_or_get_exported(self):
        points = cloud()
        candidate = dict(type="slab",basis=np.eye(3),id=73,center=np.zeros(3),
                         size=np.array([4.,4.,0.]),footprint=dict(axis=2,broad=True,
                         neighbours=[],shape=[10,10],rects=[[0,0,10,10]],occupied=100))
        parts = [candidate]
        meta = extend_surfaces(parts,points,np.zeros(3),np.eye(3),"scan.laz")
        self.assertEqual(meta["levelGrid"]["added"],1)
        self.assertTrue(candidate["previewOnly"])
        self.assertFalse(is_panel(candidate))
        panel = parts[-1]
        self.assertTrue(is_panel(panel))
        self.assertEqual(panel["id"],74)
        self.assertFalse(footprint_mask(panel["footprint"])[8:12,8:12].any())
        hits = np.zeros(2,dtype=bool)
        assign(np.array([[0.,0.,0.],[1.,1.,0.]]),parts,np.eye(3),ifc_hits=hits)
        self.assertEqual(hits.tolist(),[False,True])
        self.assertEqual(extend_surfaces(parts,points,np.zeros(3),np.eye(3),"scan.laz")["levelGrid"]["added"],0)

    def test_thin_slices_recover_a_single_vote_under_clutter(self):
        from site_planes import shifted_cells
        xy = np.random.default_rng(16).uniform(.01,.19,(30,2))
        points = np.c_[xy,np.repeat([.001,.014],[20,10])]
        self.assertEqual(len(shifted_cells(points)),0)
        votes = shifted_cells(points,fine=True)
        self.assertEqual(len(votes),1)
        self.assertAlmostEqual(votes[0,2],.001)
        self.assertEqual(votes[0,3],20)

    def test_no_planes_from_volume_noise(self):
        points = np.random.default_rng(17).uniform([-2,-2,-.25],[2,2,.25],(80000,3))
        parts = []
        extend_surfaces(parts,points,np.zeros(3),np.eye(3),"scan.laz")
        self.assertEqual(parts,[])

    def test_existing_rotated_panel_protects_its_footprint(self):
        from scipy.spatial.transform import Rotation
        part = dict(type="slab",id=5,basis=Rotation.from_euler("z",.04).as_matrix(),
                    center=np.zeros(3),size=np.array([4.3,4.3,0.]),
                    footprint=dict(axis=2,neighbours=[dict(id=4)],shape=[28,28],
                                   rects=[[0,0,28,28]],occupied=784))
        parts = [part]
        meta = extend_surfaces(parts,cloud(),np.zeros(3),np.eye(3),"scan.laz")
        self.assertEqual(meta["levelGrid"]["added"],0)
        self.assertNotIn("previewOnly",part)

    def test_dense_pass_restores_mm_coordinates_and_balances_sparse_tiles(self):
        rng = np.random.default_rng(92)
        origin = np.array([8020.,5100.,14.])
        xyz = np.vstack((rng.random((1000,3)),rng.random((50,3))+[22,0,0]))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"survey.xyz"
            np.savetxt(path,(xyz+origin)*1000)
            sample = xyz[::5]
            self.assertIs(surface_points(path,"mm",origin,sample,210,210),sample)
            dense = surface_points(path,"mm",origin,sample,len(xyz),len(sample))
            np.testing.assert_allclose(dense,xyz,atol=1.e-9)
            with patch("track1.SURFACE_LIMIT",300):
                limited = surface_points(path,"mm",origin,sample,len(xyz),len(sample))
            self.assertLessEqual(len(limited),300)
            np.testing.assert_allclose(limited[limited[:,0]>20],xyz[-50:],atol=1.e-9)

    def test_one_point_counted_once_even_when_preview_is_closer(self):
        pipe = dict(type="pipe",id=1,axis=[0.,0.,1.],radius=.10,center=np.zeros(3),length=2.)
        preview = dict(type="wall",id=2,center=np.array([.105,0,0]),size=[0,1,1])
        points = np.array([[.105,0.,0.],[.105,.4,0.]])
        hits = np.zeros(len(points),bool)
        ids,_,_ = assign(points,[pipe,preview,dict(pipe,id=3)],np.eye(3),ifc_hits=hits)
        self.assertEqual(ids.tolist(),[2,2])
        self.assertEqual(hits.tolist(),[True,False])
