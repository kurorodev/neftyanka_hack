import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial import cKDTree

from pipe_links import link_pipes
from site_pipes import assess, densify, write_report
from test_continuity import straight, tube


def pair():
    items = [straight(-.65,1),straight(.65,2)]
    p = tube()
    link_pipes(items,p,cKDTree(p),defer=True)
    return items,items[0]["gapReviews"][0],{o["id"]:o for o in items}


class DensePipeTests(unittest.TestCase):
    def test_confirm_single_scan(self):
        items,g,index = pair()
        self.assertEqual(len(items),2)
        hit,c = assess(g,{"A":tube(),"B":np.empty((0,3))},index)
        self.assertEqual(c["reason"],"linked")
        self.assertEqual(c["witnesses"],["A"])
        self.assertEqual(hit["pipeIds"],[1,2])
        self.assertEqual(hit["ends"],[1,-1])

    def test_no_stitch_of_two_blind_ends(self):
        _,g,index = pair()
        p = tube()
        _,c = assess(g,{"A":p[p[:,0]<0],"B":p[p[:,0]>0]},index)
        self.assertEqual(c["reason"],"mixed")
        self.assertFalse(c["witnesses"])

    def test_cap_detected_even_with_clean_witness(self):
        _,g,index = pair()
        y,z = np.meshgrid(np.arange(-.04,.05,.01),np.arange(-.04,.05,.01))
        cap = np.c_[np.zeros(y.size),y.ravel(),z.ravel()]
        _,c = assess(g,{"A":tube(),"B":cap},index)
        self.assertEqual(c["reason"],"obstacle")
        self.assertGreaterEqual(c["obstaclePeak"],12)

    def test_ambiguity_and_missing_points(self):
        _,g,index = pair()
        self.assertEqual(assess(g,{},index)[1]["reason"],"missing")
        self.assertEqual(assess(dict(g,ambiguous=True),{"A":tube()},index)[1]["reason"],"ambiguous")

    def test_file_mm_and_report(self):
        items,g,index = pair()
        origin = np.array([8550.,5200.,13.])
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)/"cloud.xyz"
            report = Path(d)/"gaps.csv"
            np.savetxt(src,(tube()+origin)*1000.)
            meta = {}
            densify(items,origin,meta,src,"mm")
            self.assertEqual(len(items),3)
            self.assertNotIn("gapReviews",items[0])
            self.assertEqual(meta["pipeAudit"]["added"],1)
            self.assertAlmostEqual(meta["pipeAudit"]["length"],.3)
            write_report(report,items)
            with report.open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f,delimiter=";"))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["ID вставки IFC"],"3")
            self.assertEqual(rows[0]["Подтвердили"],"input")
