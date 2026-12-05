"""Confirm, track and display independent activity groups over saved observations."""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from activity_evidence import EvidenceWindow, iou, key_for
from analysis import Track, cell, possible_people, shape_metrics


@dataclass
class ActiveGroup:
    members: frozenset
    last_seen_s: float


def best_links(old, new, threshold):
    if not old or not new:
        return {}
    scores = np.array([[iou(a,b) for b in new] for a in old])
    i,j = linear_sum_assignment(np.where(scores >= threshold,scores,0),maximize=True)
    return {int(y):int(x) for x,y in zip(i,j) if scores[x,y] >= threshold}


class Lifecycle:
    def __init__(self,cfg):
        self.cfg = cfg
        self.active = {}
        self.layout = "indeterminate"
        self.pending = None
        self.events = []
        self.next_id = 1

    def event(self,time,kind,previous=(),current=(),reason=""):
        self.events.append(dict(time_s=time,event=kind,from_ids=" ".join(previous),
                                to_ids=" ".join(current),reason=reason))

    def tick(self,t,proposal,currently_seen):
        cfg = self.cfg
        minimum = cfg["min_people"]
        for name, group in list(self.active.items()):
            if len(group.members & currently_seen) >= minimum:
                group.last_seen_s = t
            elif t-group.last_seen_s >= cfg["disappear_s"] - 1e-8:
                self.event(t,"disappeared",(name,),reason="insufficient_recent_members")
                del self.active[name]
        if not self.active:
            self.layout = "indeterminate"
        if not proposal.supported:
            self.pending = None
            return "indeterminate",proposal.reason
        groups = proposal.groups
        names = list(self.active)
        before = [self.active[n].members for n in names]
        links = best_links(before,groups,cfg["id_jaccard"])
        same_groups = len(links) == len(groups) == len(before)
        if same_groups and proposal.layout == self.layout:
            for j,i in links.items():
                self.active[names[i]].members = groups[j]
            self.pending = None
            return self.layout,proposal.reason

        # Candidate sequences require consecutive, compatible updates. Previous IDs remain provisional.
        split, merge = lineage(before,groups,cfg["event_overlap"])
        wait = cfg["birth_confirm_s"] if not names else cfg["topology_confirm_s"]
        if merge:
            wait = max(wait,cfg["merge_confirm_s"])
        signature = (proposal.layout,groups)
        if self.pending:
            layout, proposed, since = self.pending
            count = len(best_links(proposed,groups,cfg["proposal_jaccard"]))
            if layout != proposal.layout or count != len(groups) or count != len(proposed):
                since = t
        else:
            since = t
        self.pending = (*signature,since)
        if t-since < wait - 1e-8:
            return "indeterminate","pending_topology_confirmation"

        current = {}
        ids = []
        for j,group in enumerate(groups):
            if j in links:
                name = names[links[j]]
            else:
                name = f"soccer-{self.next_id:02d}"
                self.next_id += 1
                self.event(t,"created",current=(name,),reason=proposal.reason)
            current[name] = ActiveGroup(group,t)
            ids.append(name)
        for i,children in split.items():
            self.event(t,"split",(names[i],),tuple(ids[j] for j in children),"separated_groups_confirmed")
        for j,parents in merge.items():
            self.event(t,"merge",tuple(names[i] for i in parents),(ids[j],),"combined_activity_confirmed")
        merged = {i for parents in merge.values() for i in parents}
        for i,name in enumerate(names):
            if name not in current:
                self.event(t,"disappeared",(name,),reason="merged" if i in merged else "superseded")
        self.active = current
        self.layout = proposal.layout
        self.pending = None
        return self.layout,proposal.reason


def lineage(old,new,threshold):
    overlaps = [[bool(a & b) and len(a & b)/min(len(a),len(b)) >= threshold for b in new] for a in old]
    children = {i: [j for j, related in enumerate(row) if related] for i,row in enumerate(overlaps)}
    parents = {j: [i for i,row in enumerate(overlaps) if row[j]] for j in range(len(new))}
    return {i:v for i,v in children.items() if len(v)>1}, {j:v for j,v in parents.items() if len(v)>1}


def validate_settings(cfg,fps):
    for key,value in cfg.items():
        if not isinstance(value,(int,float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid activity setting {key}")
        if key.endswith(("_fraction","_iou","_jaccard")) and value > 1:
            raise ValueError(f"{key} exceeds 1")
    if cfg["half_residence_fraction"] <= .5 or cfg["min_people"] < 3 or cfg["min_people"] % 1:
        raise ValueError("Half residence must exceed 0.5 and min_people must be an integer of at least 3")
    if cfg["min_history_s"] > cfg["window_s"] or cfg["separation_s"] > cfg["window_s"]:
        raise ValueError("Evidence durations must fit in the trajectory window")
    n = round(cfg["update_s"]*fps)
    if n < 1 or not np.isclose(n/fps,cfg["update_s"]):
        raise ValueError("Activity update_s must be a whole number of input frames")
    return n


def decisions(data,pitch_views,zone,cfg,policy=None):
    """Yield immutable output snapshots. No past frames are relabelled."""
    stride = validate_settings(cfg,data["fps"])
    bbox = zone["contour"]
    mid, length = (float(bbox[:,0].min()+bbox[:,0].max())/2,float(np.ptp(bbox[:,0])))
    sync = data["mapping"]["sync"]["verified_by_event"]
    if policy is not None:
        from activity_stability import StableDecisions
        cfg = dict(cfg,min_grouped_fraction=policy.birth_fraction)
    history = EvidenceWindow(cfg,sync)
    tracker = Lifecycle(cfg)
    controller = StableDecisions(cfg,policy,tracker) if policy is not None else None
    windows = []
    decision, reason = "indeterminate","warmup"
    for frame,people in enumerate(pitch_views):
        t = data["start"] + frame/data["fps"]
        history.add_frame(people,data["ambiguity"].get(frame,set()))
        if (frame+1)%stride == 0:
            current = history.add_bin(t)
            proposal = history.propose(mid,length,capture_candidates=controller is not None)
            engine = controller if controller else tracker
            decision,reason = engine.tick(t,proposal,set(current))
            entry = dict(frame=frame,time_s=t,decision=decision,reason=reason,
                         proposed_layout=proposal.layout,proposal_reason=proposal.reason,
                         active_ids=list(tracker.active),**proposal.evidence)
            if controller:
                entry["maintenance"] = controller.evidence
            windows.append(entry)
        assigned = {}
        candidates = {}
        candidate_owners = {}
        if controller:
            for name,keys in controller.candidates.items():
                candidate_owners.update(dict.fromkeys(keys,name))
        current_owners = {}
        for name,group in tracker.active.items():
            current_owners.update(dict.fromkeys(group.members,name))
        uncertain,individual = [],[]
        for person in people:
            key = key_for(person)
            last = history.last.get(key)
            invalid = person.uncertainty_m is not None and person.uncertainty_m > cfg["max_uncertainty_m"]
            invalid |= np.linalg.norm(np.subtract(person.xy,person.raw_xy)) > cfg["max_raw_correction_m"]
            if last and t-last[0] <= cfg["member_hold_s"]:
                invalid |= np.linalg.norm(np.subtract(person.xy,last[1])) > cfg["frame_outlier_m"] + max(0,t-last[0])*cfg["max_speed_mps"]
            name = current_owners.get(key)
            if name and not invalid:
                assigned.setdefault(name,[]).append(person)
            elif not invalid and key in candidate_owners:
                candidates.setdefault(candidate_owners[key],[]).append(person)
            elif invalid or (not controller and decision == "indeterminate") or last is None or key not in history.eligible:
                uncertain.append(person)
            else:
                individual.append(person)
        status = "provisional" if decision == "indeterminate" else "confirmed"
        item = dict(frame=frame,time_s=t,decision=decision,reason=reason,groups=assigned,status=status,
                    uncertain=uncertain,individual=individual,events=tracker.events,windows=windows)
        if controller:
            item.update(group_states={name:controller.states[name] for name in assigned},candidates=candidates)
        yield item


def evaluate(data,zones,base,options,cfg,policy=None):
    pitch = [view["assigned"].get("soccer",[]) for view in base["views"]]
    results = list(decisions(data,pitch,zones["soccer"],cfg,policy))
    tracks = {key:value for key,value in base["tracks"].items() if value[0] != "soccer"}
    views,cluster_rows,frame_rows = [],[],[]
    size = options["grid_m"]
    for item,original in zip(results,base["views"]):
        frame,t = item["frame"],item["time_s"]
        weight = min(1/data["fps"],max(0,data["end"]-t))
        shapes = [g for g in original["groups"] if g[0]["zone"] != "soccer"]
        candidates = item.get("candidates",{})
        for name,people in (item["groups"] | candidates).items():
            center,hull,ellipse,hull_area,ellipse_area = shape_metrics(people)
            ids = {key_for(o) for o in people}
            cells = {cell(o.xy,size) for o in people}
            recent_cells, observed_s, span_s = cells, 0., 0.
            if name not in candidates:
                if name not in tracks:
                    tracks[name] = ("soccer",Track(name,t,t,center,ids))
                track = tracks[name][1]
                track.update(t,weight,center,ids,cells,options["recent_s"])
                recent_cells, observed_s = track.cells, track.observed_s
                span_s = t-track.first_s+weight
            low,nominal,ambiguous = possible_people(people,data["ambiguity"].get(frame,set()))
            row = dict(frame=frame,time_s=t,zone="soccer",cluster_id=name,observed_ids=nominal,
                       conditional_min=low,possible_duplicate_pairs=ambiguous,
                       center_x_m=float(center[0]),center_y_m=float(center[1]),
                       hull_m2=hull_area,ellipse_m2=ellipse_area,
                       current_grid_cells=len(cells),recent_grid_cells=len(recent_cells),
                       recent_grid_m2=len(recent_cells)*size*size,
                       observed_s=observed_s,span_s=span_s,
                       global_ids=" ".join(str(o.global_id) for o in people))
            shapes.append((row,people,hull,ellipse,tuple(recent_cells)))
        decision = frame_record(item)
        if (sum(len(v) for v in item["groups"].values())+sum(len(v) for v in candidates.values())
                +len(item["uncertain"])+len(item["individual"])
                != len(pitch[frame])):
            raise ValueError(f"Unreconciled soccer observations at frame {frame}")
        frame_rows.append(decision)
        views.append(dict(original,groups=shapes))
        for row,*_ in shapes:
            name=row["cluster_id"]
            if row["zone"]!="soccer":
                state="baseline_zone"
            else:
                state="unconfirmed" if name in candidates else item.get("group_states",{}).get(name,item["status"])
            cluster_rows.append(dict(row,current_grid_m2=row["current_grid_cells"]*size*size,group_status=state))
    zone_rows = []
    for row in base["zones"]:
        if row["zone"] == "soccer" and row["available"]:
            item = results[row["frame"]]
            unclustered = len(item["individual"])+len(item["uncertain"])
            unclustered += sum(len(group) for group in item.get("candidates",{}).values())
            row = dict(row,cluster_count=len(item["groups"]),unclustered=unclustered)
        zone_rows.append(row)
    return dict(base,views=views,clusters=cluster_rows,zones=zone_rows,tracks=tracks,
                activity_frames=frame_rows,activity_detail=results,
                events=results[-1]["events"],windows=results[-1]["windows"])


def frame_record(item):
    states=item.get("group_states")
    confirmed=(sum(s=="confirmed" for s in states.values()) if states is not None else
               len(item["groups"]) if item["status"]=="confirmed" else 0)
    record=dict(frame=item["frame"],time_s=item["time_s"],layout=item["decision"],reason=item["reason"],
                confirmed_groups=confirmed,displayed_groups=len(item["groups"]), id_members=";".join(
                    f'{k}:'+' '.join(str(o.global_id) for o in v) for k,v in sorted(item["groups"].items())),
                individuals=" ".join(str(o.global_id) for o in item["individual"]),
                uncertain=" ".join(str(o.global_id) for o in item["uncertain"]))
    if states is not None:
        record.update(group_states=";".join(f"{k}:{v}" for k,v in sorted(states.items())),
                      temporary_groups=sum(v=="temporarily_retained" for v in states.values()),
                      unconfirmed_candidates=len(item["candidates"]),
                      candidate_members=";".join(f'{k}:'+' '.join(str(o.global_id) for o in people)
                                                 for k,people in sorted(item["candidates"].items())))
    return record


def baseline_frames(base,fps,start):
    for i,view in enumerate(base["views"]):
        groups = {row["cluster_id"]:people for row,people,*_ in view["groups"] if row["zone"]=="soccer"}
        yield frame_record(dict(frame=i,time_s=start+i/fps,decision="baseline_single_group",reason="inside_pitch",
                                groups=groups,status="confirmed",individual=[],uncertain=[]))


def stability(result):
    frames = result["activity_detail"]
    last, changes, per_id = {}, Counter(), Counter()
    jaccards = []
    prior = {}
    for item in frames:
        groups = {k:{key_for(o) for o in people} for k,people in item["groups"].items()}
        assignments = {key:n for n,ids in groups.items() for key in ids}
        for key,name in assignments.items():
            if key in last and last[key] != name:
                changes[key] += 1
            last[key] = name
        for name in groups.keys() & prior.keys():
            jaccards.append(iou(groups[name],prior[name]))
        per_id.update(groups.keys())
        prior = groups
    return dict(layout_frames=dict(Counter(item["decision"] for item in frames)),
                event_counts=dict(Counter(e["event"] for e in result["events"])),
                membership_id_changes=sum(changes.values()),
                members_with_group_change=len(changes),
                adjacent_frame_member_jaccard=float(np.mean(jaccards)) if jaccards else None,
                displayed_frames_by_id=dict(per_id))
