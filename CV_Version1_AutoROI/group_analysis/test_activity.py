import unittest
from pathlib import Path

import numpy as np

from activity import Lifecycle, decisions, key_for, lineage, validate_settings
from activity_evidence import EvidenceWindow, Proposal
from activity_scenarios import CASES, fixture, run_case
from dataset import Observation, load_json


CFG = load_json(Path(__file__).with_name("activity_settings.json"))


class ActivityEvidenceTests(unittest.TestCase):
    def test_reject_bad_step_and_window(self):
        with self.assertRaises(ValueError):
            validate_settings(dict(CFG,update_s=.53),10)
        with self.assertRaises(ValueError):
            validate_settings(dict(CFG,window_s=4),10)

    def test_bin_median_and_impossible_jump(self):
        tracks = EvidenceWindow(CFG,True)
        def point(x):
            return Observation(1,0,"wide","wide_1",(x,20),(x,20),.1)
        for x in (20,20,95,20,20):
            tracks.add_frame([point(x)],set())
        position = tracks.add_bin(.5)[(1,0)][0]
        np.testing.assert_array_equal(position,[20,20])
        tracks.add_frame([point(95)],set())
        self.assertEqual(tracks.add_bin(1.),{})

    def test_disappear_without_invented_observations(self):
        life=Lifecycle(CFG)
        members=frozenset((i,0) for i in range(1,4))
        known=Proposal((members,),"one_half","matched",{})
        missing=Proposal((),"indeterminate","no_observations",{})
        self.assertEqual(life.tick(0,known,members)[0],"indeterminate")
        self.assertEqual(life.tick(1.5,known,members)[0],"one_half")
        name=next(iter(life.active))
        life.tick(2.5,missing,set())
        self.assertIn(name,life.active)
        life.tick(4.5,missing,set())
        self.assertFalse(life.active)
        self.assertEqual(life.events[-1]["event"],"disappeared")

    def test_lineage_distinguishes_split_and_merge(self):
        a,b={1,2,3},{4,5,6}
        self.assertEqual(lineage([a|b],[a,b],.3),({0:[0,1]},{}))
        self.assertEqual(lineage([a,b],[a|b],.3),({},{0:[0,1]}))

    def test_unverified_views_cannot_establish_cross_view_separation(self):
        from dataclasses import replace
        data,views,zone,_,_=fixture("split_halves")
        data["mapping"]["sync"]["verified_by_event"]=False
        views=[[replace(o,camera="zoom") if o.global_id>6 else o for o in people] for people in views]
        result=list(decisions(data,views,zone,CFG))
        self.assertTrue(all(e["decision"]=="indeterminate" for e in result))
        self.assertTrue(any(e["reason"]=="separation_or_exchange_unresolved" for e in result))


class LabelledActivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results={case:run_case(case,CFG) for case in CASES}

    def test_detect_labelled_court_layouts(self):
        for case,layout,count in (("whole_pitch","whole_pitch",1),("one_half","one_half",1),
                                  ("split_halves","split_halves",2),("three_regions","multiple_regions",3)):
            with self.subTest(case=case):
                frames,metric,_=self.results[case]
                self.assertTrue(any(row["decision"]==layout and len(row["groups"])==count
                                    for row in frames if row["time_s"]>=10))
                self.assertGreater(metric["group_count_accuracy"],.8)
                self.assertGreater(metric["pair_f1"],.8)
        frames,_,_=self.results["one_half"]
        self.assertTrue(any(o.global_id==9 for item in frames for o in item["individual"]))

    def test_transient_separation_and_approach_have_no_topology_events(self):
        for case in ("transient_split","brief_proximity"):
            with self.subTest(case=case):
                frames,_,_=self.results[case]
                self.assertFalse({"split","merge"} & {ev["event"] for ev in frames[-1]["events"]})

    def test_missing_members_and_aliases_keep_group_ids_without_ghosts(self):
        items,metric,_=self.results["misses_and_id_churn"]
        _,views,_,_,_=fixture("misses_and_id_churn")
        for item,people in zip(items,views):
            allocated=[key_for(o) for group in item["groups"].values() for o in group]
            self.assertEqual(len(allocated),len(set(allocated)))
            self.assertTrue(set(allocated)<={key_for(o) for o in people})
        self.assertEqual(metric["adjacent_id_switches_same_truth"],0)
        before = next(n for n,g in items[215]["groups"].items() if any(o.global_id==3 for o in g))
        after = next(n for n,g in items[270]["groups"].items() if any(o.global_id==103 for o in g))
        self.assertEqual(before,after)
        self.assertTrue(any(o.global_id==6 for o in items[184]["uncertain"]))

    def test_sustained_split_and_merge_keep_a_surviving_id(self):
        items,_,_=self.results["actual_split_merge"]
        events=items[-1]["events"]
        split=next(e for e in events if e["event"]=="split")
        merge=next(e for e in events if e["event"]=="merge")
        self.assertGreaterEqual(split["time_s"],19)
        self.assertGreater(merge["time_s"],split["time_s"])
        self.assertIn(split["from_ids"],split["to_ids"].split())
        self.assertIn(merge["to_ids"],merge["from_ids"].split())
