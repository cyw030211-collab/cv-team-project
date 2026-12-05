import unittest
from dataclasses import replace
from pathlib import Path

from activity import ActiveGroup,Lifecycle,decisions,key_for
from activity_evidence import CandidateSnapshot,Proposal
from activity_scenarios import fixture
from activity_stability import StableDecisions,policy_for
from dataset import load_json


CFG=load_json(Path(__file__).with_name("activity_settings.json"))
A=frozenset((i,0) for i in range(1,4))
B=frozenset((i,0) for i in range(4,7))
C=frozenset((i,0) for i in range(7,10))
INDEPENDENT={"independent":True,"integrated":False}
UNRESOLVED={"independent":False,"integrated":False}
INTEGRATED={"independent":False,"integrated":True}


def pair_proposal(eligible,complete="split_halves",reason="too_many_unassociated_trajectories"):
    evidence={"eligible_ids":eligible}
    snapshot=CandidateSnapshot((A,B),6/eligible,{(0,1):INDEPENDENT},("one_half","one_half"),
                               complete_groups=(A,B),complete_layout=complete,complete_reason="test")
    return Proposal((),"indeterminate",reason,evidence,snapshot)


def established(cfg,variant):
    life=Lifecycle(cfg)
    life.active={"soccer-01":ActiveGroup(A,0.),"soccer-02":ActiveGroup(B,0.)}
    life.next_id=3
    life.layout="split_halves"
    return StableDecisions(cfg,policy_for(variant),life)


class StabilityPolicyTests(unittest.TestCase):
    def test_new_uncertain_candidate_does_not_veto_an_independent_pair(self):
        engine=established(CFG,"partial")
        relations={(0,1):INDEPENDENT,(0,2):UNRESOLVED,(1,2):UNRESOLVED}
        # Added candidate may change the global layout, not the existing A/B evidence.
        evidence=CandidateSnapshot((A,B,C),1.,relations,("one_half",)*3)
        proposal=Proposal((),"indeterminate","separation_or_exchange_unresolved",{"eligible_ids":9},evidence)
        decision,reason=engine.tick(1.,proposal,A|B|C)
        self.assertEqual(decision,"indeterminate")
        self.assertEqual(reason,"partial_relationships_confirmed")
        self.assertEqual(engine.states,{"soccer-01":"confirmed","soccer-02":"confirmed"})
        self.assertEqual(engine.candidates,{"candidate-03":C})
        self.assertEqual(engine.evidence["relations"][0]["state"],"independent")
        self.assertFalse(engine.lifecycle.events)

    def test_integration_with_new_candidate_forces_review(self):
        engine=established(CFG,"combined")
        relations={(0,1):INDEPENDENT,(0,2):INTEGRATED,(1,2):UNRESOLVED}
        evidence=CandidateSnapshot((A,B,C),1.,relations,("one_half",)*3)
        proposal=Proposal((),"indeterminate","separation_or_exchange_unresolved",{"eligible_ids":9},evidence)
        decision,_=engine.tick(1.,proposal,A|B|C)
        self.assertEqual(decision,"indeterminate")
        self.assertEqual(engine.states["soccer-01"],"temporarily_retained")
        self.assertIn("soccer-01",engine.evidence["threatened_ids"])
        self.assertNotIn("confirmed",engine.states.values())
        self.assertFalse(engine.lifecycle.events)

    def test_maintenance_fraction_recovers_only_existing_same_topology(self):
        proposal=pair_proposal(10)
        for mode in ("hysteresis","combined"):
            engine=established(CFG,mode)
            self.assertEqual(engine.tick(1.,proposal,A|B),("split_halves","retained_at_lower_coverage"))
            self.assertFalse(engine.lifecycle.events)
        engine=established(CFG,"hysteresis")
        wrong=pair_proposal(10,complete="multiple_regions")
        self.assertEqual(engine.tick(1.,wrong,A|B)[0],"indeterminate")
        engine=StableDecisions(CFG,policy_for("combined"),Lifecycle(CFG))
        for i in range(20):
            self.assertEqual(engine.tick(i*.5,proposal,A|B)[0],"indeterminate")
        self.assertFalse(engine.lifecycle.active)

    def test_temporary_shortfall_recovers_and_sustained_shortfall_expires(self):
        engine=established(CFG,"combined")
        low=pair_proposal(12)
        good=pair_proposal(10)
        self.assertEqual(engine.tick(.5,low,A|B)[0],"indeterminate")
        self.assertEqual(engine.states["soccer-01"],"temporarily_retained")
        self.assertFalse(engine.candidates)
        self.assertEqual(engine.tick(3.5,good,A|B)[0],"split_halves")
        self.assertEqual(engine.below_since,{})
        engine.tick(4.,low,A|B)
        engine.tick(7.5,low,A|B)
        self.assertEqual(len(engine.lifecycle.active),2)
        engine.tick(8.,low,A|B)
        self.assertFalse(engine.lifecycle.active)
        self.assertEqual([e["reason"] for e in engine.lifecycle.events],["maintenance_coverage_expired"]*2)

    def test_expiry_preserves_parents_during_a_supported_merge(self):
        data,views,zone,_,_=fixture("actual_split_merge")
        for mode in ("hysteresis","combined"):
            with self.subTest(mode=mode):
                result=list(decisions(data,views,zone,CFG,policy_for(mode)))
                events=result[-1]["events"]
                merge,=[e for e in events if e["event"]=="merge"]
                self.assertAlmostEqual(merge["time_s"],53.4)
                self.assertEqual(merge["from_ids"],"soccer-01 soccer-02")
                self.assertFalse(any(e["reason"]=="maintenance_coverage_expired" for e in events))

    def test_unverified_cross_camera_evidence_stays_unresolved(self):
        data,views,zone,_,_=fixture("split_halves")
        data["mapping"]["sync"]["verified_by_event"]=False
        views=[[replace(o,camera="zoom") if o.global_id>6 else o for o in people] for people in views]
        result=list(decisions(data,views,zone,CFG,policy_for("combined")))
        self.assertTrue(all(r["decision"]=="indeterminate" and not r["groups"] for r in result))
        self.assertTrue(any(r["candidates"] for r in result))

    def test_missing_observations_are_never_drawn_or_counted(self):
        data,views,zone,_,_=fixture("misses_and_id_churn")
        result=list(decisions(data,views,zone,CFG,policy_for("combined")))
        for item,seen in zip(result,views):
            grouped=[o for group in (item["groups"] | item["candidates"]).values() for o in group]
            partition=grouped+item["individual"]+item["uncertain"]
            self.assertCountEqual(list(map(key_for,partition)),list(map(key_for,seen)))

    def test_invalid_policy_values_rejected(self):
        with self.assertRaises(ValueError):
            policy_for("combined",{"birth_grouped_fraction":.55,"retain_grouped_fraction":.65,
                                   "below_retention_expire_s":4})
