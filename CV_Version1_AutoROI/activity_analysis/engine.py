"""Fuse measured motion, independent patterns and stable spatial group evidence."""

import math
from collections import Counter

from ball import Possession
from movement import Movement, validate_settings
from patterns import MotionPatterns

VARIANTS = {
    "Baseline": (False, False, False),
    "A": (True, False, False),
    "B": (True, True, False),
    "C": (False, False, True),
    "D": (True, True, True),
}
ACTIVITIES = ("soccer", "running", "walking", "other_group", "individual_dwell", "unknown")


def independent_motion(f, cfg):
    return bool(
        f["history_s"] >= cfg["min_activity_s"]
        and f["run_fraction"] >= cfg["running_fraction"]
        and f["speed_cv"] is not None
        and f["speed_cv"] <= cfg["max_speed_cv"]
        and f["straightness"] >= cfg["min_straightness"]
    )


def individual_activity(f, cfg):
    if not f["valid"] or f["history_s"] < cfg["min_activity_s"]:
        return "unknown", 0.0, "insufficient_reliable_history"
    if f["stop_fraction"] >= cfg["dwell_fraction"]:
        return "individual_dwell", 0.7, "persistent_low_displacement"
    if f["walk_fraction"] >= cfg["walking_fraction"]:
        return "walking", 0.65, "persistent_walking_motion"
    if f["run_fraction"] >= cfg["running_fraction"] and f["speed_cv"] <= cfg["max_speed_cv"]:
        return "running", 0.65, "sustained_regular_running_motion"
    return "unknown", 0.0, "mixed_motion_without_activity_context"


def inherit_membership(t, events, established, membership_since, hold_s, confirm_s):
    """Carry only known members through an already confirmed spatial topology event."""
    for event in events:
        if event["event"] not in ("split", "merge") or event["time_s"] > t + 1e-8:
            continue
        if t - event["time_s"] > 1e-8:
            continue
        parents, children = event["from_ids"].split(), event["to_ids"].split()
        trusted = {
            key: last
            for (name, key), last in established.items()
            if name in parents and t - last <= hold_s + 1e-8
        }
        for child in children:
            for key, last in trusted.items():
                established[child, key] = last
                membership_since[child, key] = (t - confirm_s, t)


def analyze_variant(data, reference, cfg, variant, balls=(), soccer_context=None):
    validate_settings(cfg)
    use_features, use_patterns, use_ball = VARIANTS[variant]
    sync = data["mapping"]["sync"]["verified_by_event"]
    motion, patterns, possession = Movement(cfg, sync), MotionPatterns(cfg), Possession(cfg)
    context = None
    if soccer_context is not None:
        from soccer_context import PitchContext

        context = PitchContext(
            soccer_context, cfg, data.get("calibration", {}).get("soccer_dimensions_m", (100, 68))
        )
    person_rows, group_rows, timeline, candidate_rows = [], [], [], []
    membership_since, established, last_activity = {}, {}, {}
    pattern_labels = {}
    next_pattern = -math.inf
    ordered_balls = sorted(balls, key=lambda b: b.time_s)
    ball_index = 0
    for item in reference:
        t = item["time_s"]
        frame = item["frame"]
        people = list(data["observed"].get(frame, {}).values())
        ambiguous_ids = {gid for pair in data["ambiguity"].get(frame, set()) for gid in pair}
        features = motion.update(t, people, ambiguous_ids)
        if use_patterns and t >= next_pattern - 1e-8:
            pattern_labels = patterns.update(t, features, sync)
            next_pattern = t + cfg["pattern_update_s"]
        current_balls = []
        while ball_index < len(ordered_balls) and ordered_balls[ball_index].time_s <= t + 1e-8:
            ball = ordered_balls[ball_index]
            if ball.time_s > t - 1 / data["fps"] - 1e-8:
                current_balls.append(ball)
            ball_index += 1
        if use_ball:
            possession.update(t, current_balls, features, sync)
        inherit_membership(
            t,
            item["events"],
            established,
            membership_since,
            cfg["activity_hold_s"],
            cfg["member_confirm_s"],
        )
        groups, ownership, group_state = {}, {}, {}
        for name, observed in item["groups"].items():
            state = item.get("group_states", {}).get(name, item["status"])
            candidates = [
                features[(o.global_id, o.segment)]
                for o in observed
                if (o.global_id, o.segment) in features
                and features[(o.global_id, o.segment)]["valid"]
            ]
            members = set(f["segment_key"] for f in candidates)
            evidence = possession.evidence(members) if use_ball else {"supported": False}
            kept = []
            for f in candidates:
                key = f["segment_key"]
                pair = (name, key)
                if (
                    pair in membership_since
                    and t - membership_since[pair][1] <= cfg["max_gap_s"] + 1e-8
                ):
                    since = membership_since[pair][0]
                else:
                    since = t
                membership_since[pair] = (since, t)
                trusted = (
                    pair in established and t - established[pair] <= cfg["activity_hold_s"] + 1e-8
                )
                # Motion can veto a new passer, never split existing teammates by heading.
                contacts = sum(
                    e["from_key"] == key or e["to_key"] == key for e in possession.transfers
                )
                pattern_age = pattern_labels.get(key, (None, 0.0))[1]
                passer = (
                    use_patterns
                    and independent_motion(f, cfg)
                    and pattern_age >= cfg["pattern_cohesion_s"]
                    and not trusted
                    and contacts < cfg["soccer_min_transfers"]
                )
                ready = (
                    not use_patterns
                    or trusted
                    or (t - since >= cfg["member_confirm_s"] - 1e-8 and not passer)
                )
                if ready:
                    kept.append(f)
                    established[pair] = t
            if len(kept) >= 3:
                groups[name] = kept
                group_state[name] = state
                for f in kept:
                    ownership[f["segment_key"]] = name
        group_labels = {}
        context_reasons = {}
        if context is not None:
            groups, context_reasons = context.update(t, item, features)
            group_state = dict.fromkeys(groups, "context_candidate")
            ownership = {
                f["segment_key"]: name for name, members in groups.items() for f in members
            }
        candidate_ownership = {}
        for candidate_name, observed in item.get("candidates", {}).items():
            candidates = [
                features[(o.global_id, o.segment)]
                for o in observed
                if (o.global_id, o.segment) in features
            ]
            for f in candidates:
                candidate_ownership[f["segment_key"]] = candidate_name
            candidate_rows.append(
                dict(
                    frame=frame,
                    time_s=t,
                    candidate_id=candidate_name,
                    status="unconfirmed_spatial_component",
                    reason=item["reason"],
                    member_ids=" ".join(str(f["global_id"]) for f in candidates),
                    observed_ids=len(candidates),
                )
            )
        for name, members in groups.items():
            keys = {f["segment_key"] for f in members}
            evidence = (
                possession.evidence(keys)
                if use_ball
                else {"supported": False, "transfers": 0, "owners": 0, "ball_ids": []}
            )
            label, score, reason = "unknown", 0.0, "spatial_group_does_not_identify_sport"
            if evidence["supported"]:
                label, score, reason = "soccer", 0.8, "stable_group_and_repeated_ball_transfers"
            elif context is not None:
                label, score, reason = "soccer", soccer_context["base_score"], context_reasons[name]
            elif use_features:
                label, score, reason = (
                    "other_group",
                    0.6,
                    "persistent_spatial_group_activity_unspecified",
                )
            if group_state[name] not in ("confirmed", "context_candidate"):
                score *= 0.6
                reason += ";provisional_group"
            # Group activity survives a brief loss of ball evidence, with explicit expiry.
            prior = last_activity.get(("group", name))
            if label == "soccer":
                last_activity[("group", name)] = (t, label, score)
            elif prior and t - prior[0] <= cfg["activity_hold_s"]:
                label, score, reason = (
                    prior[1],
                    prior[2] * 0.75,
                    "temporarily_retained_soccer_context",
                )
            group_labels[name] = (label, score, reason)
            xy = [(f["x_m"], f["y_m"]) for f in members]
            cells = {(math.floor(x / cfg["grid_m"]), math.floor(y / cfg["grid_m"])) for x, y in xy}
            from spatial import shapes

            hull, ellipse = shapes(xy)
            group_rows.append(
                dict(
                    frame=frame,
                    time_s=t,
                    cluster_id=name,
                    group_state=group_state[name],
                    activity=label,
                    activity_status="context_candidate"
                    if context is not None and not evidence["supported"]
                    else "rule_supported",
                    evidence_score=score,
                    reason=reason,
                    member_ids=" ".join(str(f["global_id"]) for f in members),
                    segment_keys=" ".join(sorted(keys)),
                    observed_ids=len(members),
                    center_x_m=sum(x for x, _ in xy) / len(xy),
                    center_y_m=sum(y for _, y in xy) / len(xy),
                    current_grid_m2=len(cells) * cfg["grid_m"] ** 2,
                    hull_m2=hull,
                    ellipse_m2=ellipse,
                    ball_transfers=evidence["transfers"],
                    ball_owner_ids=evidence["owners"],
                    ball_ids=" ".join(evidence["ball_ids"]),
                )
            )
        counts = Counter()
        for f in features.values():
            key = f["segment_key"]
            name = ownership.get(key)
            if name:
                activity, score, reason = group_labels[name]
            elif use_features:
                activity, score, reason = individual_activity(f, cfg)
                if context is not None and context.inside(f):
                    activity, score, reason = (
                        "unknown",
                        0.0,
                        "pitch_participation_context_unresolved",
                    )
            else:
                activity, score, reason = "unknown", 0.0, "no_semantic_activity_evidence"
            if not f["valid"]:
                activity, score, reason = "unknown", 0.0, f["quality_reason"]
                name = None
            counts[activity] += 1
            pattern, cohesion = pattern_labels.get(key, (None, None))
            person_rows.append(
                dict(
                    f,
                    frame=frame,
                    time_s=t,
                    activity=activity,
                    activity_status="context_candidate"
                    if name and context is not None
                    else "rule_supported"
                    if activity != "unknown"
                    else "unresolved",
                    action=f["action"] if use_features else "unknown",
                    cluster_id=name,
                    group_state=group_state.get(name),
                    candidate_cluster_id=candidate_ownership.get(key),
                    motion_pattern_id=pattern,
                    pattern_cohesion_s=cohesion,
                    evidence_score=score,
                    reason=reason,
                    score_kind="uncalibrated_rule_score",
                )
            )
        weight = min(1 / data["fps"], max(0, data["end"] - t))
        timeline.append(
            dict(
                frame=frame,
                time_s=t,
                sample_s=weight,
                observed_ids=len(people),
                groups=len(groups),
                unconfirmed_candidates=len(item.get("candidates", {})),
                **(
                    {
                        "soccer_components": context.evidence["component_count"],
                        "soccer_game_count": context.evidence["game_count_estimate"],
                        "soccer_game_count_status": context.evidence["game_count_status"],
                        "soccer_game_count_min": context.evidence["game_count_min"],
                        "soccer_game_count_max": context.evidence["game_count_max"],
                    }
                    if context is not None
                    else {}
                ),
                **{a: counts[a] for a in ACTIVITIES},
                **{a + "_ratio": counts[a] / len(people) if people else None for a in ACTIVITIES},
                **{
                    a + "_groups": sum(label[0] == a for label in group_labels.values())
                    for a in ACTIVITIES
                },
            )
        )
        for cache in (membership_since, established):
            for key in list(cache):
                last = cache[key][1] if cache is membership_since else cache[key]
                if t - last > cfg["activity_window_s"]:
                    del cache[key]
    expected = sum(len(v) for v in data["observed"].values())
    if len(person_rows) != expected:
        raise ValueError(f"Observation reconciliation failed: {len(person_rows)} != {expected}")
    return dict(
        people=person_rows,
        groups=group_rows,
        candidate_groups=candidate_rows,
        timeline=timeline,
        events=list(reference[-1]["events"]) if reference else [],
        ball_rows=possession.rows,
        transfers=possession.all_transfers,
        context_events=context.events if context is not None else [],
    )
