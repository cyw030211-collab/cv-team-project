"""Independent activity confirmation and asymmetric membership coverage."""
from dataclasses import dataclass
import math
from pathlib import Path

from activity import best_links, lineage
from activity_evidence import Proposal
from dataset import load_json


VARIANTS = {
    "activity": (False, False),
    "partial": (True, False),
    "hysteresis": (False, True),
    "combined": (True, True),
}


@dataclass(frozen=True)
class Policy:
    partial: bool
    hysteresis: bool
    birth_fraction: float
    retain_fraction: float
    expiry_s: float

    @property
    def maintenance_fraction(self):
        return self.retain_fraction if self.hysteresis else self.birth_fraction


def policy_for(variant,settings=None):
    partial,hysteresis = VARIANTS[variant]
    if not (partial or hysteresis):
        return None
    if settings is None:
        settings = load_json(Path(__file__).with_name("activity_stability_settings.json"))
    birth,retain,expiry = (settings[k] for k in ("birth_grouped_fraction","retain_grouped_fraction",
                                               "below_retention_expire_s"))
    if not all(type(x) in (int,float) and math.isfinite(x) for x in (birth,retain,expiry)):
        raise ValueError("Activity stability settings must be finite numbers.")
    if not 0 < retain < birth <= 1 or expiry <= 0:
        raise ValueError("Require 0 < retention < birth <= 1 and positive expiry.")
    return Policy(partial,hysteresis,birth,retain,expiry)


def conflict_indices(old,candidates,threshold):
    """Graph splits, shared ownership and explicit integration are re-review signals."""
    relations = candidates.relations
    components = candidates.components
    splits,merges = lineage(old,components,threshold)
    conflicts = set(splits) | {i for parents in merges.values() for i in parents}
    for (a,b),rel in relations.items():
        if rel["integrated"]:
            for i,group in enumerate(old):
                if any(len(group & components[j])/min(len(group),len(components[j])) >= threshold
                       for j in (a,b)):
                    conflicts.add(i)
    return conflicts


def relation_state(rel):
    if rel and rel["integrated"]:
        return "integration_evidence"
    if rel and rel["independent"]:
        return "independent"
    return "unresolved"


class StableDecisions:
    def __init__(self,cfg,policy,lifecycle):
        self.cfg = cfg
        self.policy = policy
        self.lifecycle = lifecycle
        self.below_since = {}
        self.states = {}
        self.candidates = {}
        self.evidence = {}

    def retention_proposal(self,proposal,old):
        snapshot = proposal.candidates
        policy = self.policy
        # Only an unchanged, fully supported topology may use the lower threshold.
        if not (policy.hysteresis and old and snapshot and
                proposal.reason=="too_many_unassociated_trajectories" and
                snapshot.coverage>=policy.retain_fraction and
                snapshot.complete_layout==self.lifecycle.layout and
                snapshot.complete_layout!="indeterminate"):
            return None
        groups = snapshot.complete_groups
        raw = snapshot.components
        if len(raw)!=len(groups) or len(groups)!=len(old):
            return None
        linked = best_links(old,groups,self.cfg["id_jaccard"])
        if len(linked)!=len(old) or conflict_indices(old,snapshot,self.cfg["event_overlap"]):
            return None
        return Proposal(groups,snapshot.complete_layout,"retained_at_lower_coverage",proposal.evidence,snapshot)

    def tick(self,t,proposal,now):
        tracker = self.lifecycle
        cfg, policy = self.cfg,self.policy
        prior = [g.members for g in tracker.active.values()]
        override = self.retention_proposal(proposal,prior)
        decision,reason = tracker.tick(t,override or proposal,now)
        names = list(tracker.active)
        old = [tracker.active[n].members for n in names]
        snapshot = proposal.candidates
        groups = snapshot.components if snapshot else ()
        links = best_links(old,groups,cfg["id_jaccard"])
        conflicts = conflict_indices(old,snapshot,cfg["event_overlap"]) if snapshot else set()
        names_for_candidate = {j:names[i] for j,i in links.items()}
        eligible = proposal.evidence["eligible_ids"]
        matched_coverage = sum(len(groups[j]) for j in links)/eligible if eligible else 0.
        tracked_states = {name:"temporarily_retained" for name in names}
        locally_confirmed = set()
        if decision!="indeterminate":
            locally_confirmed.update(names)
        elif policy.partial and snapshot and (not proposal.supported or reason=="pending_topology_confirmation"):
            good = sorted(j for j,i in links.items() if i not in conflicts)
            # Local confirmation uses fresh evidence between the surviving established groups.
            if len(good)>1:
                supported = [j for j in good if all(
                    k==j or relation_state(snapshot.relations.get(tuple(sorted((j,k)))))=="independent"
                    for k in good
                )]
            elif len(good)==len(names)==1:
                supported = good if snapshot.local_layouts[good[0]]==tracker.layout else []
            else:
                supported = []
            coverage = sum(len(groups[j]) for j in supported)/eligible if eligible else 0.
            if coverage>=policy.maintenance_fraction:
                for j in supported:
                    name=names_for_candidate[j]
                    tracker.active[name].members=groups[j]
                    locally_confirmed.add(name)
                if supported:
                    reason="partial_relationships_confirmed"

        pending_lineage = set()
        if tracker.pending and proposal.supported:
            splits,merges = lineage(old,proposal.groups,cfg["event_overlap"])
            pending_lineage = set(splits) | {i for parents in merges.values() for i in parents}
        under_review = {names[i] for i in pending_lineage}

        if policy.hysteresis:
            matched_names = set(names_for_candidate.values())
            for name in names:
                coverage_ok = matched_coverage >= policy.maintenance_fraction and name in matched_names
                if name in locally_confirmed or coverage_ok:
                    self.below_since.pop(name,None)
                else:
                    since = self.below_since.setdefault(name,t)
                    # A supported transition is still provisional. Keep its parent IDs
                    # until the ordinary topology gate accepts or rejects the proposal.
                    if name not in under_review and t-since >= policy.expiry_s - 1e-8:
                        tracker.event(t,"disappeared",(name,),reason="maintenance_coverage_expired")
                        del tracker.active[name]
                        del tracked_states[name]
                        tracker.pending=None
            if not tracker.active:
                tracker.layout="indeterminate"
            self.below_since={k:v for k,v in self.below_since.items() if k in tracker.active}

        self.states = {name:("confirmed" if name in locally_confirmed else state)
                       for name,state in tracked_states.items()}
        if decision=="indeterminate":
            # Linked components already have a group state. Keep only unlinked candidates here.
            self.candidates={f"candidate-{j+1:02d}":group for j,group in enumerate(groups)
                             if names_for_candidate.get(j) not in self.states}
        else:
            self.candidates={}
        relations=[]
        for (a,b),relation in (snapshot.relations.items() if snapshot else ()):
            relations.append(dict(left_candidate=a+1,right_candidate=b+1,
                                  left_group=names_for_candidate.get(a),
                                  right_group=names_for_candidate.get(b),
                                  state=relation_state(relation),**relation))
        self.evidence=dict(candidate_coverage=snapshot.coverage if snapshot else None,
                           matched_coverage=matched_coverage,
                           maintenance_fraction=policy.maintenance_fraction,
                           threatened_ids=[names[i] for i in sorted(conflicts)],
                           pending_lineage_ids=sorted(under_review),
                           locally_confirmed=sorted(locally_confirmed),
                           relations=relations)
        return decision,reason
