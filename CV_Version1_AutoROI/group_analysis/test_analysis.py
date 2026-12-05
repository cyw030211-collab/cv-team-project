import unittest
from pathlib import Path

from analysis import CourtUsage, GroupTracker, analyze, dbscan, possible_people, shape_metrics
from dataset import Observation, load_json, resolve_zones

OPTIONS = load_json(Path(__file__).with_name("zones.json"))["analysis"]


def person(gid,x,y,camera="wide"):
    return Observation(gid,0,camera,f"{camera}_{gid}",(x,y),(x,y),.3)


class GroupAnalysisTests(unittest.TestCase):
    def test_dbscan_keeps_noise_and_separates_components(self):
        groups = dbscan([(0,0),(1,0),(8,0),(8,1),(18,0)],2,2)
        self.assertEqual([sorted(g) for g in groups],[[0,1],[2,3]])

    def test_ambiguous_id_uses_one_to_one_range(self):
        people = [person(1,0,0), person(2,1,0), person(3,0,0,"zoom")]
        self.assertEqual(possible_people(people,{(1,3),(2,3),(1,2)}),(2,3,1))
        self.assertEqual(possible_people(people,{(1,2)}),(3,3,0))

    def test_pitch_group_spans_distance_and_brief_missing_frame(self):
        cfg = {"zones":[{"id":"soccer","kind":"pitch","polygon":[[0,0],[20,0],[20,10],[0,10]],
                         "observations_validated":True}]}
        data = {"start":0,"end":.3,"fps":10,"frame_count":4,"ambiguity":{},
                "mapping":{"sync":{"verified_by_event":False}},
                "observed":{0:{1:person(1,1,1),2:person(2,17,1)},
                            2:{1:person(1,10,4),2:person(2,19,8),3:person(3,30,2)}}}
        result = analyze(data,resolve_zones(cfg,{}),OPTIONS)
        self.assertEqual([r["observed_ids"] for r in result["clusters"]],[2,2])
        self.assertEqual(len(result["tracks"]),1)
        self.assertFalse(result["views"][1]["groups"])
        self.assertEqual(result["checks"]["outside_available_zones"],1)
        self.assertAlmostEqual(sum(result["heat_people"].values()),.4)

    def test_adjacent_zones_do_not_join(self):
        cfg={"zones":[{"id":"court","kind":"track","polygon":[[0,0],[6,0],[6,5],[0,5]],
                       "observations_validated":True},
                      {"id":"track","kind":"track","polygon":[[6,0],[12,0],[12,5],[6,5]],
                       "observations_validated":True}]}
        data={"start":0,"end":1,"fps":2,"frame_count":1,"ambiguity":{},
              "mapping":{"sync":{"verified_by_event":False}},
              "observed":{0:{1:person(1,5.9,2),2:person(2,6.1,2),3:person(3,6,1)}}}
        result=analyze(data,resolve_zones(cfg,{}),OPTIONS)
        self.assertFalse(result["clusters"])
        self.assertEqual(result["checks"]["zone_overlap_unassigned"],1)
        self.assertEqual([r["unclustered"] for r in result["zones"]],[1,1])

    def test_degenerate_geometry_has_no_ellipse(self):
        _, _, ellipse, area, ellipse_area = shape_metrics([person(1,0,0),person(2,1,0),person(3,2,0)])
        self.assertIsNone(ellipse)
        self.assertEqual(area,0)
        self.assertIsNone(ellipse_area)

    def court(self, available=True):
        return resolve_zones({"zones":[{"id":"court","kind":"court","observations_validated":available,
                                        "polygon":[[0,0],[10,0],[10,7],[0,7]],
                                        "left":[[0,0],[5,0],[5,7],[0,7]],
                                        "right":[[5,0],[10,0],[10,7],[5,7]]}]},{})["court"]

    def test_unavailable_court_has_blank_counts(self):
        state=CourtUsage(OPTIONS).update(self.court(False),[person(1,1,0)],[],0,.1,True)
        self.assertEqual(state["court_state"],"indeterminate")
        self.assertIsNone(state["left"])

    def test_crowds_on_both_halves_are_not_full_court(self):
        court,usage=self.court(),CourtUsage(OPTIONS)
        people=[person(1,2,2),person(2,2,3),person(3,8,2),person(4,8,3)]
        groups=[{(1,0),(2,0)},{(3,0),(4,0)}]
        for i in range(30):
            state=usage.update(court,people,groups,i/10,.1,True)
        self.assertEqual(state["court_state"],"independent_halves_likely")
        self.assertEqual(state["crossing_ids"],0)

    def test_confirmed_crossings_and_sync_are_required(self):
        for verified in (True,False):
            court,usage=self.court(),CourtUsage(OPTIONS)
            for i in range(30):
                x=4.7 if i<20 else 5.3
                people=[person(1,x,2),person(2,10-x,3),person(3,2,2),person(4,8,3)]
                state=usage.update(court,people,[],i/10,.1,verified)
            self.assertEqual(state["court_state"],"full_court_likely" if verified else "indeterminate")
