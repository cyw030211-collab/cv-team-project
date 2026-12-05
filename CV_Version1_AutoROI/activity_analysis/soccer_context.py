"""Optional pitch-context soccer hypotheses, separate from the number of games.

Ball observations strengthen the hypothesis but are not required. Existing graph
components supply membership; unresolved relationships are never counted as
independent soccer games merely because there are multiple components.
"""

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment


def validate_context_settings(cfg):
    for key, value in cfg.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid soccer context setting: {key}")
    for key in ("max_parallel_fraction", "parallel_alignment", "id_jaccard", "base_score"):
        if cfg[key] > 1:
            raise ValueError(f"{key} exceeds one")
    if cfg["min_people"] < 3 or int(cfg["min_people"]) != cfg["min_people"]:
        raise ValueError("Soccer hypotheses require at least three people")


@dataclass
class Component:
    members: frozenset
    since: float
    last: float
    source: str
    supported: bool = False


def latest_window(item, t):
    # The original generator shares its window list between snapshots.
    # Never read a later decision when replaying a past frame.
    return next((w for w in reversed(item.get("windows", [])) if w["time_s"] <= t + 1e-8), {})


def component_relation(left, right, window):
    relations = window.get("maintenance", {}).get("relations", [])
    for row in relations:
        a = row.get("left_group") or f"candidate-{row['left_candidate']:02d}"
        b = row.get("right_group") or f"candidate-{row['right_candidate']:02d}"
        if {a, b} == {left, right}:
            return row.get("state", "unresolved")
    return "unresolved"


class PitchContext:
    def __init__(self, cfg, movement_cfg, dimensions=(100, 68)):
        validate_context_settings(cfg)
        self.cfg, self.motion = cfg, movement_cfg
        self.length, self.width = dimensions
        self.active = {}
        self.next_id = 1
        self.events = []
        self.evidence = {}

    def inside(self, f):
        return 0 <= f["x_m"] <= self.length and 0 <= f["y_m"] <= self.width

    def independent_runner(self, f):
        return bool(
            f["history_s"] >= self.motion["min_activity_s"]
            and f["run_fraction"] >= self.motion["running_fraction"]
            and f["speed_cv"] is not None
            and f["speed_cv"] <= self.motion["max_speed_cv"]
            and f["straightness"] >= self.motion["min_straightness"]
        )

    def qualified(self, members):
        cfg = self.cfg
        if len(members) < cfg["min_people"]:
            return False, "too_few_reliable_members"
        moving = [
            f
            for f in members
            if f["history_s"] >= cfg["min_history_s"]
            and f["mean_speed_mps"] is not None
            and f["mean_speed_mps"] >= self.motion["stop_mps"]
        ]
        if len(moving) < cfg["min_moving_people"]:
            return False, "insufficient_collective_movement"
        xy = np.array([[f["x_m"], f["y_m"]] for f in members])
        if np.linalg.norm(np.ptp(xy, axis=0)) < cfg["min_extent_m"]:
            return False, "compact_waiting_or_sideline_group"
        velocity = np.array([[f["vx_mps"], f["vy_mps"]] for f in moving])
        norms = np.linalg.norm(velocity, axis=1)
        directions = velocity[norms >= self.motion["stop_mps"]]
        alignment = (
            float(
                np.linalg.norm(
                    (directions / np.linalg.norm(directions, axis=1)[:, None]).mean(axis=0)
                )
            )
            if len(directions)
            else 0.0
        )
        parallel = sum(
            f["run_fraction"] is not None
            and f["run_fraction"] >= self.motion["running_fraction"]
            and f["speed_cv"] is not None
            and f["speed_cv"] <= self.motion["max_speed_cv"]
            and f["straightness"] >= self.motion["min_straightness"]
            for f in moving
        ) / len(moving)
        if parallel >= cfg["max_parallel_fraction"] and alignment >= cfg["parallel_alignment"]:
            return False, "parallel_independent_running_flow"
        return True, "persistent_pitch_component_with_collective_movement"

    def update(self, t, item, features):
        cfg = self.cfg
        available = {
            f["segment_key"]: f for f in features.values() if f["valid"] and self.inside(f)
        }
        trusted = (
            set().union(*(g.members for g in self.active.values() if t - g.last <= cfg["hold_s"]))
            if self.active
            else set()
        )
        proposals = []
        for source, people in (item["groups"] | item.get("candidates", {})).items():
            members = []
            for person in people:
                f = features.get((person.global_id, person.segment))
                if f is None or f["segment_key"] not in available:
                    continue
                members.append(f)
            current_keys = {f["segment_key"] for f in members}
            established_context = (
                any(
                    g.supported
                    and t - g.last <= cfg["hold_s"]
                    and len(g.members & current_keys) >= len(current_keys) * 0.5
                    for g in self.active.values()
                )
                if current_keys
                else False
            )
            if established_context:
                members = [
                    f
                    for f in members
                    if not self.independent_runner(f) or f["segment_key"] in trusted
                ]
            good, reason = self.qualified(members)
            if good:
                proposals.append((source, frozenset(f["segment_key"] for f in members), reason))
        # Reuse the existing independent/integrated relationship evidence.
        window = latest_window(item, t)
        while True:
            pair = next(
                (
                    (a, b)
                    for a, b in combinations(range(len(proposals)), 2)
                    if component_relation(proposals[a][0], proposals[b][0], window)
                    == "integration_evidence"
                ),
                None,
            )
            if pair is None:
                break
            a, b = pair
            proposals[a] = (
                proposals[a][0],
                proposals[a][1] | proposals[b][1],
                "existing_integration_evidence",
            )
            del proposals[b]
        names = [n for n, g in self.active.items() if t - g.last <= cfg["hold_s"]]
        scores = np.array(
            [
                [
                    len(self.active[n].members & p[1]) / len(self.active[n].members | p[1])
                    for p in proposals
                ]
                for n in names
            ]
        )
        links = {}
        if scores.size:
            ii, jj = linear_sum_assignment(scores, maximize=True)
            links = {
                int(j): names[i]
                for i, j in zip(ii, jj, strict=True)
                if scores[i, j] >= cfg["id_jaccard"]
            }
        matched = set()
        for j, (source, members, _) in enumerate(proposals):
            name = links.get(j)
            if name is None:
                name = f"pitch-{self.next_id:02d}"
                self.next_id += 1
                self.active[name] = Component(members, t, t, source)
                self.events.append(dict(time_s=t, event="hypothesis_created", cluster_id=name))
            group = self.active[name]
            # A gap longer than retention needs a fresh confirmation window.
            if not group.supported and t - group.last > cfg["pending_gap_s"]:
                group.since = t
            group.members, group.last, group.source = members, t, source
            matched.add(name)
        groups, reasons = {}, {}
        claimed = set()
        ordered = sorted(
            self.active.items(), key=lambda pair: (pair[0] not in matched, pair[1].since, pair[0])
        )
        for name, group in ordered:
            if t - group.last > cfg["hold_s"]:
                self.events.append(dict(time_s=t, event="hypothesis_expired", cluster_id=name))
                del self.active[name]
                continue
            if t - group.since < cfg["confirm_s"] - 1e-8:
                continue
            if not group.supported and name not in matched:
                continue
            members = [available[k] for k in group.members if k in available and k not in claimed]
            if len(members) < cfg["min_people"]:
                continue
            groups[name] = members
            claimed.update(f["segment_key"] for f in members)
            if not group.supported:
                group.supported = True
                self.events.append(dict(time_s=t, event="hypothesis_supported", cluster_id=name))
            reasons[name] = (
                "pitch_context_without_required_ball"
                if name in matched
                else "temporarily_retained_pitch_context"
            )
        pairs = [
            (
                a,
                b,
                component_relation(self.active[a].source, self.active[b].source, window)
                if a in matched and b in matched
                else "unresolved",
            )
            for a, b in combinations(groups, 2)
        ]
        count = len(groups)
        # One component is an observed hypothesis; multiple components count as
        # separate games only when all inter-component relations support independence.
        independent = bool(pairs) and all(state == "independent" for _, _, state in pairs)
        if not count:
            status, game_count = "no_supported_context", None
        elif count == 1:
            status, game_count = "one_observed_component", 1
        elif independent:
            status, game_count = "separation_supported", count
        else:
            status, game_count = "one_or_multiple_games_unresolved", None
        self.evidence = dict(
            component_count=count,
            game_count_estimate=game_count,
            game_count_status=status,
            game_count_min=1 if count else None,
            game_count_max=count if count else None,
            relations=[dict(left=a, right=b, state=s) for a, b, s in pairs],
            scope="observed_soccer_context_hypotheses_not_ground_truth",
        )
        return groups, reasons
