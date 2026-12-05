"""Evidence for spatial activity from a causal window of measured positions."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.sparse.csgraph import connected_components


def key_for(person):
    return person.global_id, person.segment


def longest_run(mask):
    run = best = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(run, best)
    return best


@dataclass
class Proposal:
    groups: tuple
    layout: str
    reason: str
    evidence: dict
    candidates: object = None

    @property
    def supported(self):
        return self.layout != "indeterminate"


@dataclass
class CandidateSnapshot:
    """Evidence for maintenance retained separately from the global proposal."""
    components: tuple
    coverage: float
    relations: dict
    local_layouts: tuple
    complete_groups: tuple = ()
    complete_layout: str = "indeterminate"
    complete_reason: str = ""


class EvidenceWindow:
    def __init__(self, cfg, sync_verified):
        self.cfg = cfg
        self.sync_verified = sync_verified
        self.bins = deque()
        self.samples = defaultdict(list)
        self.last = {}
        self.eligible = set()

    def add_frame(self, people, ambiguity):
        uncertain = {gid for pair in ambiguity for gid in pair}
        for person in people:
            if person.uncertainty_m is not None and person.uncertainty_m > self.cfg["max_uncertainty_m"]:
                continue
            if np.linalg.norm(np.subtract(person.xy, person.raw_xy)) > self.cfg["max_raw_correction_m"]:
                continue
            self.samples[key_for(person)].append((person.xy, person.camera, person.global_id in uncertain))

    def add_bin(self, time_s):
        cfg = self.cfg
        batch = {}
        for key, values in self.samples.items():
            point = np.median([v[0] for v in values], axis=0)
            previous = self.last.get(key)
            dt = time_s - previous[0] if previous else 0
            if previous and 0 < dt <= cfg["member_hold_s"] and (
                np.linalg.norm(point - previous[1]) > cfg["max_speed_mps"] * dt + cfg["jump_margin_m"]
            ):
                continue
            self.last[key] = (time_s, point)
            camera = Counter(v[1] for v in values).most_common(1)[0][0]
            ambiguous = sum(v[2] for v in values) > len(values) / 2
            batch[key] = (point, camera, ambiguous)
        self.samples.clear()
        self.bins.append((time_s, batch))
        while time_s - self.bins[0][0] >= cfg["window_s"] - 1e-8:
            self.bins.popleft()
        for key, (t, _) in list(self.last.items()):
            if time_s - t >= cfg["window_s"]:
                del self.last[key]
        return batch

    def propose(self, midpoint, length, *, capture_candidates=False):
        cfg = self.cfg
        step = cfg["update_s"]
        batches = [batch for _, batch in self.bins]
        recent = set().union(*(batch.keys() for timestamp, batch in self.bins
                               if self.bins[-1][0] - timestamp <= cfg["member_hold_s"] + 1e-8))
        counts = Counter(key for batch in batches for key in batch)
        ambiguous = Counter(key for batch in batches for key, (_, _, flag) in batch.items() if flag)
        keys = sorted(key for key in recent if counts[key] * step >= cfg["min_history_s"] - 1e-8
                      and ambiguous[key] / counts[key] <= cfg["max_ambiguous_fraction"])
        self.eligible = set(keys)
        evidence = dict(window_s=len(batches)*step, recent_ids=len(recent), eligible_ids=len(keys),
                        support_edges=0, candidate_sizes=[], relations=[], groups=[], sync_verified=self.sync_verified)

        candidates = None
        coverage_ok = True

        def outcome(groups, layout, reason):
            if candidates is not None:
                candidates.complete_groups = groups
                candidates.complete_layout = layout
                candidates.complete_reason = reason
            if not coverage_ok:
                return Proposal((), "indeterminate", "too_many_unassociated_trajectories", evidence, candidates)
            return Proposal(groups, layout, reason, evidence, candidates)

        def unknown(reason):
            return outcome((), "indeterminate", reason)

        if len(batches)*step < cfg["min_history_s"] - 1e-8:
            return unknown("warmup")
        if not recent:
            return unknown("no_reliable_observations")
        if len(keys) < cfg["min_people"] or len(keys)/len(recent) < cfg["min_eligible_fraction"]:
            return unknown("insufficient_trajectory_coverage")

        pos = np.full((len(batches), len(keys), 2), np.nan)
        cam = np.full(pos.shape[:2], "", dtype=object)
        for i, batch in enumerate(batches):
            for j, key in enumerate(keys):
                if key in batch:
                    pos[i,j], cam[i,j], _ = batch[key]
        valid = np.isfinite(pos[:,:,0])
        individual_cells = [footprint(pos[:,j], cfg["activity_cell_m"]) for j in range(len(keys))]
        edges = np.zeros((len(keys),len(keys)),dtype=bool)
        for a,b in combinations(range(len(keys)),2):
            common = valid[:,a] & valid[:,b]
            if not self.sync_verified:
                common &= cam[:,a] == cam[:,b]
            if common.sum()*step < cfg["min_shared_s"] - 1e-8:
                continue
            gaps = np.linalg.norm(pos[common,a] - pos[common,b], axis=1)
            near = np.mean(gaps <= cfg["proximity_m"])
            area_overlap = iou(individual_cells[a], individual_cells[b])
            if np.quantile(gaps,.75) <= cfg["region_distance_m"] and (
                near >= cfg["proximity_fraction"] or area_overlap >= cfg["trajectory_iou"]
            ):
                edges[a,b] = edges[b,a] = True
        # A lone contact must not make two independently dense regions a single component.
        support = edges.astype(np.int32)
        edges &= support @ support >= min(1, cfg["min_people"]-2)
        evidence["support_edges"] = int(edges.sum()//2)
        _, labels = connected_components(edges, directed=False)
        components = [set(np.flatnonzero(labels==index)) for index in sorted(set(labels))]
        groups = [group for group in components if len(group) >= cfg["min_people"]]
        evidence["candidate_sizes"] = sorted(map(len,groups),reverse=True)
        if not groups:
            return unknown("no_supported_component")
        coverage = sum(map(len,groups))/len(keys)
        coverage_ok = coverage >= cfg["min_grouped_fraction"]
        if not coverage_ok and not capture_candidates:
            return unknown("too_many_unassociated_trajectories")
        if capture_candidates:
            raw = tuple(frozenset(keys[i] for i in group) for group in groups)
            local = [
                single_layout(layout_evidence(pos,cam,g,midpoint,step,cfg,self.sync_verified),length,cfg)[0]
                for g in groups
            ]
            candidates = CandidateSnapshot(raw,coverage,{},tuple(local))

        # Merge strongly interacting components; require reliable separation of the remainder.
        while len(groups) > 1:
            geometry = [ActivityFootprint(pos,cam,group,cfg) for group in groups]
            relations = [(a,b,relationship(geometry[a],geometry[b],cfg,self.sync_verified))
                         for a,b in combinations(range(len(groups)),2)]
            evidence["relations"].extend(r for _,_,r in relations)
            if candidates is not None and not candidates.relations:
                candidates.relations = {(a,b):r for a,b,r in relations}
            interacting = [(a,b) for a,b,r in relations if r["integrated"]]
            if not interacting:
                if not all(r["independent"] for _,_,r in relations):
                    return unknown("separation_or_exchange_unresolved")
                break
            a,b = interacting[0]
            groups[a] |= groups[b]
            del groups[b]

        summaries = [layout_evidence(pos,cam,g,midpoint,step,cfg,self.sync_verified) for g in groups]
        evidence["groups"] = summaries
        member_groups = tuple(frozenset(keys[i] for i in group) for group in groups)
        if len(groups) == 1:
            return outcome(member_groups,*single_layout(summaries[0],length,cfg))
        if len(groups) == 2 and (
            (summaries[0]["left_fraction"] >= cfg["half_residence_fraction"] and
             summaries[1]["right_fraction"] >= cfg["half_residence_fraction"]) or
            (summaries[1]["left_fraction"] >= cfg["half_residence_fraction"] and
             summaries[0]["right_fraction"] >= cfg["half_residence_fraction"])
        ):
            return outcome(member_groups,"split_halves","separated_opposing_half_residence")
        return outcome(member_groups,"multiple_regions","separated_activity_footprints")


def single_layout(summary,length,cfg):
    if max(summary["left_fraction"],summary["right_fraction"]) >= cfg["half_residence_fraction"]:
        return "one_half","persistent_half_residence"
    if summary["span_m"] >= length*cfg["full_span_fraction"] and summary["crossing_ids"] >= cfg["min_crossing_ids"]:
        return "whole_pitch","shared_territory_and_center_crossings"
    return "indeterminate","single_component_court_use_unclear"


def footprint(points, size):
    points = np.asarray(points).reshape(-1,2)
    points = points[np.isfinite(points[:,0])]
    return {tuple(cell) for cell in np.floor(points/size).astype(int)}


def iou(a,b):
    return len(a & b)/len(a | b) if a or b else 0.


class ActivityFootprint:
    def __init__(self,pos,cam,members,cfg):
        ids = sorted(members)
        self.points = pos[:,ids]
        self.cam = cam[:,ids]
        self.cells = footprint(self.points,cfg["activity_cell_m"])
        self.centers = np.full((len(pos),2),np.nan)
        self.radii = np.zeros(len(pos))
        self.cameras = []
        for i, points in enumerate(self.points):
            valid = np.isfinite(points[:,0])
            seen = points[valid]
            self.cameras.append(set(self.cam[i,valid]))
            if len(seen) >= 2:
                center = np.median(seen,axis=0)
                self.centers[i] = center
                self.radii[i] = max(cfg["activity_cell_m"]/2,np.quantile(np.linalg.norm(seen-center,axis=1),.8))


def exchanges(home, away, cfg, sync_verified):
    hits = eligible = 0
    dt = cfg["update_s"]
    for index in range(home.points.shape[1]):
        points = home.points[:,index]
        valid = np.isfinite(points[:,0]) & np.isfinite(home.centers[:,0]) & np.isfinite(away.centers[:,0])
        if not sync_verified:
            valid &= [camera in other for camera, other in zip(home.cam[:,index],away.cameras)]
        if valid.sum()*dt < cfg["min_shared_s"] - 1e-8:
            continue
        eligible += 1
        distance = np.linalg.norm(points-away.centers,axis=1)
        own = np.linalg.norm(points-home.centers,axis=1)
        visit = valid & (distance <= away.radii + cfg["separation_gap_m"]) & (distance+cfg["separation_gap_m"] < own)
        hits += longest_run(visit)*dt >= cfg["exchange_dwell_s"] - 1e-8
    return hits, eligible


def relationship(a,b,cfg,sync_verified):
    valid = np.isfinite(a.centers[:,0]) & np.isfinite(b.centers[:,0])
    if not sync_verified:
        valid &= [bool(left & right) for left,right in zip(a.cameras,b.cameras)]
    gap = np.linalg.norm(a.centers-b.centers,axis=1)-a.radii-b.radii
    separated = valid & (gap >= cfg["separation_gap_m"])
    duration = longest_run(separated)*cfg["update_s"]
    overlap = iou(a.cells,b.cells)
    left, ln = exchanges(a,b,cfg,sync_verified)
    right, rn = exchanges(b,a,cfg,sync_verified)
    exchange = (left+right)/(ln+rn) if ln+rn else None
    supported = valid.sum()*cfg["update_s"] >= cfg["min_shared_s"] - 1e-8 and (
        ln+rn >= (a.points.shape[1]+b.points.shape[1])*cfg["min_eligible_fraction"]
    )
    share = float(separated.sum()/valid.sum()) if valid.any() else 0.
    independent = (supported and duration >= cfg["separation_s"] - 1e-8
                   and share >= cfg["separation_fraction"] and overlap <= cfg["max_footprint_iou"]
                   and exchange is not None and exchange <= cfg["max_exchange_fraction"])
    integrated = (supported and (overlap >= cfg["merge_footprint_iou"]
                  or (exchange is not None and exchange > cfg["max_exchange_fraction"])))
    return dict(separated_s=duration,separated_fraction=share,activity_iou=overlap,
                exchange_fraction=exchange,exchange_ids=int(left+right),compared_ids=ln+rn,
                shared_s=float(valid.sum()*cfg["update_s"]),independent=bool(independent),
                integrated=bool(integrated))


def layout_evidence(pos,cam,group,midpoint,step,cfg,sync_verified):
    indices = sorted(group)
    x = pos[:,indices,0]
    band = cfg["centerline_margin_m"]
    side = np.where(x < midpoint-band,-1,np.where(x > midpoint+band,1,0))
    known = np.isfinite(x)
    count = int(known.sum())
    crossings = 0
    crossing_ids = 0
    for j,k in enumerate(indices):
        previous = None
        hits = 0
        for i,s in enumerate(side[:,j]):
            if not s:
                continue
            if previous and previous[1] != s and (i-previous[0])*step <= cfg["crossing_gap_s"] + 1e-8 and (
                sync_verified or cam[i,k] == cam[previous[0],k]
            ):
                hits += 1
            previous = (i,s)
        crossings += hits
        crossing_ids += hits > 0
    span = float(np.quantile(x[known],.95)-np.quantile(x[known],.05))
    return dict(size=len(group),left_fraction=float((side==-1).sum()/count),
                right_fraction=float((side==1).sum()/count),span_m=span,
                crossing_ids=crossing_ids, crossings=crossings,
                crossing_per_person_min=60*crossings/(count*step))
