import tempfile
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial import cKDTree

from semantics import assign
from site_tiles import windows, merge, corner_fit, file_points


def pipe(x=0.,y=0.,sign=1,block="a",radius=.1):
    return dict(type="pipe",center=np.array([x,y,0.]),axis=np.array([float(sign),0.,0.]),
                length=2.,radius=radius,support=150,residual=.002,blocks=[block])


class Blocks(unittest.TestCase):
    def test_partition(self):
        p=np.array([[x,0.,0.] for x in (-20.,-2.,-.1,0.,1.99,2.,19.99,20.)])
        tiles=list(windows(p,np.eye(3),20.,2.))
        np.testing.assert_array_equal(np.concatenate([t[1] for t in tiles]),np.arange(8))
        self.assertEqual(set(tiles[1][2]),set(range(1,8)))
        self.assertEqual(set(tiles[0][2]),set(range(5)))

    def test_join(self):
        a,b=pipe(),pipe(1.5,sign=-1,block="b")
        c=dict(pipe(.5),blocks=[],station="S004",length=.6)
        for items in ([a,b,c],[c,b,a]):
            result,stats=merge(items)
            self.assertEqual(stats,dict(merged=2,extensions=1,multiBlock=1))
            self.assertEqual(result[0]["stationsSeen"],["S004"])
            self.assertEqual(result[0]["length"],3.5)
            np.testing.assert_allclose(result[0]["center"],[.75,0,0])
        self.assertEqual(a["length"],2.)

    def test_no_bridge_or_parallel(self):
        for other in (pipe(2.01),pipe(y=.05),pipe(radius=.135)):
            self.assertEqual(len(merge([pipe(),other])[0]),2)
        self.assertFalse(merge([])[0])

    def test_arc_seam(self):
        def arc(angle,width):
            return dict(pipe(),type="shell",sweep=width,axis=np.array([0.,0.,1.]),
                        startDir=np.array([np.cos(angle),np.sin(angle),0.]))
        full,short=arc(0.,6.15),arc(-1.,1.65)
        kept,_=merge([short,full])
        self.assertEqual(len(kept),1)
        self.assertEqual(kept[0]["sweep"],6.15)
        self.assertEqual(len(merge([short,arc(1.,2.)])[0]),2)

    def test_corner_and_pipe(self):
        x,y=np.meshgrid(np.linspace(-.9,.9,20),np.linspace(-.1,.16,40))
        panel=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.1)]
        corner=np.vstack([panel,panel[:,[0,2,1]]])
        self.assertTrue(corner_fit(pipe(),corner,cKDTree(corner)))
        theta=y.ravel()*24
        scan=np.vstack([corner,np.c_[x.ravel(),.1*np.sin(theta),.1*np.cos(theta)]])
        self.assertFalse(corner_fit(pipe(),scan,cKDTree(scan)))

    def test_indexed_assignment(self):
        scan=np.random.default_rng(42).uniform(-1.,1.,(5000,3))
        objects=[dict(pipe(),id=1),dict(pipe(.7,.02),id=2)]
        for a,b in zip(assign(scan,objects,np.eye(3)),assign(scan,objects,np.eye(3),cKDTree(scan))):
            np.testing.assert_array_equal(a,b)

    def test_workshop_across_four_blocks(self):
        from site_tiles import detect, assemble, ROOT
        from collections import Counter
        data=file_points(ROOT/"Sample-workshop.laz","m",20.)
        points,origin,basis,_,meta=data
        result=assemble(detect(*data,20.,2.),points,basis,meta,origin=origin,cloud=ROOT/'Sample-workshop.laz')
        self.assertEqual(len(meta["tiles"]),4)
        self.assertEqual(Counter(o["type"] for o in result),
                         dict(column=6,beam=3,shell=1,pipe=6,bend=3,slab=2,wall=2))
        walls=sorted((o for o in result if o["type"]=="wall"),key=lambda o:o["area"])
        for wall,area in zip(walls,(40.,60.)):
            self.assertLessEqual(wall["area"],area)
            self.assertGreater(wall["area"],.90*area)
            self.assertEqual(len(wall["footprint"]["neighbours"]),2)
        self.assertEqual(meta["surfaceEdges"],3)
        planes=sorted((o for o in result if o["type"]=="slab"),key=lambda o:o["center"][2])
        self.assertAlmostEqual(planes[0]["center"][2]+origin[2],0.,places=3)
        self.assertTrue(85.<planes[0]["area"]<=96.)
        self.assertAlmostEqual(planes[1]["center"][2]+origin[2],3.55,places=3)

    def test_mm(self):
        with tempfile.TemporaryDirectory() as d:
            xyz=Path(d)/"cloud.xyz"
            p=np.arange(360).reshape(-1,3)*100.
            np.savetxt(xyz,p)
            sample,origin,_,_,meta=file_points(xyz,"mm",20.)
            np.testing.assert_allclose(sample+origin,p/1000.,atol=1e-12)
            self.assertEqual(meta["records"],120)
