import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from dense_planes import refine, source_blocks, files_xyz
from planar import footprint_mask, rectangles, is_panel
from semantics import assign


def patch():
    mask = np.ones((20,20),bool)
    mask[6:14,6:14] = False
    return dict(type="slab",id=4,basis=np.eye(3),center=np.array([2.,2.,0.]),
                residual=.002,size=np.array([4.,4.,0.]),area=mask.sum()*.04,
                footprint=dict(axis=2,broad=True,neighbours=[],shape=[20,20],
                               occupied=int(mask.sum()),rects=list(rectangles(mask))))


def measurements(i,j):
    u,v = np.mgrid[.025:.20:.05,.025:.20:.05].reshape(2,-1)
    return np.column_stack((u+i*.2,v+j*.2,np.zeros(len(u))))


class DensePlanes(unittest.TestCase):
    def test_fill_only_measured_and_connected(self):
        obj = patch()
        groups = [measurements(i,6) for i in (6,7,8)]
        groups.append(measurements(9,9))  # independent patch inside the void
        groups.append(measurements(9,6)[:7])
        line = measurements(10,6)
        line[:,1] = 1.3
        groups.append(line)
        slope = measurements(11,6)
        slope[:,2] = .2*(slope[:,0]-2.3)
        groups.append(slope)
        groups.append(measurements(12,6)+[0,0,.016])
        stats = refine([obj],np.array_split(np.vstack(groups),11),np.eye(3))
        self.assertEqual(stats["addedCells"],3)
        self.assertAlmostEqual(stats["addedArea"],.12)
        self.assertEqual(obj["footprint"]["extraSupport"],48)
        self.assertFalse(is_panel(obj))
        mask = footprint_mask(obj["footprint"])
        self.assertTrue(mask[6:9,6].all())
        self.assertFalse(mask[9:14,6:14].any())
        ids,_,_ = assign(np.array([[1.3,1.3,0],[1.9,1.9,0]]),[obj],np.eye(3))
        self.assertEqual(ids.tolist(),[4,0])

    def test_rotated_plane(self):
        obj = patch()
        basis = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
        obj.update(center=basis@obj["center"],basis=basis,type="wall")
        result = refine([obj],[measurements(6,7)@basis.T],basis)
        self.assertEqual(result["addedCells"],1)

    def test_aligned_file_offsets(self):
        with tempfile.TemporaryDirectory() as d:
            a,b = Path(d)/"a.xyz",Path(d)/"b.txt"
            a.write_text("# header\n100000 200000 1000\n\n100100 200000 1000\n")
            b.write_text("0 0 0\n")
            args = SimpleNamespace(station=None,cloud=a,align=[str(b)],units="mm")
            origin = np.array([100.,200.,1.])
            mat = np.eye(4)
            mat[:3,3] = origin
            reports = [dict(toProject=np.eye(4)),dict(toProject=mat)]
            data = np.vstack(list(source_blocks(args,reports,Path(d),origin)))
            np.testing.assert_allclose(data,[[0,0,0],[.1,0,0],[0,0,0]],atol=1e-8)
            self.assertEqual(len(list(files_xyz(a,"mm",batch=1))),2)
            b.write_text("0 nan 1\n")
            with self.assertRaises(ValueError):
                list(files_xyz(b,"m"))
