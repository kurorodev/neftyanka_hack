import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmark_steel_gaps import audit
from station_choice import select, shortlist, evaluate
from steel_gaps import inspect, intervals
from test_steel_gaps import series


def station(name,x):
    return SimpleNamespace(name=name,origin=(x,0.,0.),count=100)


class AutoStations(unittest.TestCase):
    def test_bounds_filter_and_rotation(self):
        from steel_gaps import context_points
        from scipy.spatial.transform import Rotation
        a,p = series()
        gaps = list(intervals(a))
        s = station("test",1.)
        s.angles = (13.,5.,41.)
        rot = Rotation.from_euler("xyz",s.angles,degrees=True).as_matrix()
        origin = np.array([101.,-34.,25.])
        local = (p+origin-s.origin)@rot
        def blocks(st,regions):
            lo,hi = regions[0]
            self.assertTrue(((local>=lo)&(local<=hi)).all())
            yield np.vstack([local,[0.,0.,0.]])
        with patch("recap.station_blocks",side_effect=blocks):
            picked = context_points(s,origin,gaps)
        self.assertGreater(len(picked),100)
        self.assertLess(np.max(np.abs(picked)),.61)

    def test_cap_and_tie_break(self):
        members,p = series()
        gaps = list(intervals(members))
        stations = {n:station(n,1) for n in ("e","d","c","b","a")}
        with patch("station_choice.context_points",return_value=p):
            picks,_,info = select(stations,set(),np.zeros(3),gaps,p[:0])
        self.assertEqual(info["screened"],["a","b","c"])
        self.assertEqual(picks[0][0],"a")

    def test_select_independent_of_count_and_distance(self):
        members,p = series()
        gaps = list(intervals(members))
        stations = {n:station(n,x) for x,n in enumerate(("anchor","near","better","blank"))}
        stations["remote"] = station("remote",20)
        scans = {"near":np.repeat(p[len(p)//3:],3,axis=0),"better":p,"blank":p[:0]}
        with patch("station_choice.context_points",side_effect=lambda st,*_:scans[st.name]):
            picks,extra,info = select(stations,{"anchor"},np.zeros(3),gaps,p[:0])
        self.assertEqual(info["screened"],["better","blank","near"])
        self.assertEqual(info["selected"],["better"])
        self.assertEqual(len(extra),len(p))
        inspect(members,p[:0],gaps,picks=picks)
        self.assertEqual(members[-1]["contextStation"],"better")
        self.assertEqual(gaps[0]["stationTrials"][0]["reason"],"selected")

    def test_different_station_for_each_gap(self):
        a,p = series()
        b,q = series()
        for o in b:
            o["id"] += 2
            o["center"][0] += 4
        q[:,0] += 4
        members = a+b
        gaps = list(intervals(members))
        st = {k:station(k,i) for i,k in enumerate(("a","b"))}
        with patch("station_choice.context_points",side_effect=lambda s,*_:p if s.name=="a" else q) as read:
            picks,_,_ = select(st,set(),np.zeros(3),gaps,p[:0])
        self.assertEqual(read.call_count,2)
        inspect(members,p[:0],gaps,picks=picks)
        self.assertEqual([o["contextStation"] for o in members[4:]],["a","b"])

    def test_no_gain_and_no_candidates(self):
        a,p = series()
        gaps = list(intervals(a))
        with patch("station_choice.context_points",return_value=p):
            picks,extra,info = select({"a":station("a",2)},set(),np.zeros(3),gaps,p)
        self.assertEqual((picks,len(extra),info["selected"]),({},0,[]))
        self.assertEqual(gaps[0]["stationTrials"][0]["reason"],"no_gain")
        self.assertFalse(shortlist({},set(),np.zeros(3),gaps))
        self.assertFalse(shortlist({"a":station("a",2)},set(),np.zeros(3),[]))

    def test_reject_loss_of_existing_reach(self):
        a,p = series()
        gap, = intervals(a)
        with patch("station_choice.spans",return_value=[(-.25,.55)]):
            row = evaluate(gap,p,[(-.5,-.1)],p,"s",1.)
        self.assertEqual(row["reason"],"loss")

    def test_screened_but_rejected_not_used_for_validation(self):
        scene = dict(objects=[],frameGaps=[],run=dict(source="a",steelRefinement=dict(
            context=dict(mode="auto",screened=["b","c"],selected=["b"]))))
        st = [station(n,i) for i,n in enumerate("abcd")]
        with patch("benchmark_steel_gaps.block_stations",return_value=st), \
             patch("benchmark_steel_gaps.read_cloud",return_value=(np.zeros((2,3)),0.)) as read:
            scene["origin"] = np.zeros(3)
            report = audit(scene,{})
        self.assertEqual([s["station"] for s in report["comparison"]],["d"])
        self.assertEqual(read.call_count,1)
