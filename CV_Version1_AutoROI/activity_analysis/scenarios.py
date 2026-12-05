"""Deterministic, explicitly synthetic activities and ball trajectories."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from ball import BallObservation
from baseline_bridge import (
    SNAPSHOT,
    Observation,
    decisions,
    load_json,
    policy_for,
    topology_fixture,
)
from engine import VARIANTS, analyze_variant
from evaluation import score_synthetic

CASES = (
    "same_speed_soccer_runner",
    "opposite_soccer_directions",
    "passing_bystander",
    "stopped_soccer_player",
    "missing_ball",
    "two_soccer_groups",
    "split_merge",
    "global_id_switch",
    "independent_same_direction_runners",
    "stationary_individuals",
)


def fixture(case):
    if case not in CASES:
        raise ValueError(case)
    fps = 10.0
    end = 36.0
    topology = case == "split_merge"
    if topology:
        data, views, zone, labels, _ = topology_fixture("actual_split_merge")
        data["observed"] = {i: {o.global_id: o for o in people} for i, people in enumerate(views)}
        truth = {
            (i, o.global_id): ("other_group", labels[i][(o.global_id, o.segment)][1])
            for i, people in enumerate(views)
            for o in people
        }
        return data, views, zone, truth, []
    n = int(end * fps) + 1
    views, truth, balls = [], {}, []
    for frame in range(n):
        t = frame / fps
        people = []
        if case == "independent_same_direction_runners":
            entries = [(i + 1, (3 * t, 15 + i * 2), "running", None) for i in range(4)]
        elif case == "stationary_individuals":
            entries = [
                (i + 1, (8 + i * 30, 10 + i * 15), "individual_dwell", None) for i in range(3)
            ]
        else:
            count = 12 if case == "two_soccer_groups" else 6
            entries = []
            for i in range(count):
                center = 24 if i < 6 else 76
                angle = i * math.pi / 3 + (0.6 if i % 6 == 0 else 0.19) * t
                xy = (center + 5 * math.cos(angle), 30 + 5 * math.sin(angle))
                if case == "opposite_soccer_directions":
                    sign = 1 if i < 3 else -1
                    xy = (center + sign * 5 * math.sin(0.6 * t), 18 + i * 4)
                if case == "stopped_soccer_player" and i == 0 and 18 <= t < 20.5:
                    angle = 0.6 * 18
                    xy = (center + 5 * math.cos(angle), 30 + 5 * math.sin(angle))
                elif case == "stopped_soccer_player" and i == 0 and t >= 20.5:
                    angle = 0.6 * (t - 2.5)
                    xy = (center + 5 * math.cos(angle), 30 + 5 * math.sin(angle))
                gid = i + 1
                if case == "global_id_switch" and i == 0 and t >= 20:
                    gid = 101
                entries.append((gid, xy, "soccer", "team_A" if i < 6 else "team_B"))
            if case in ("same_speed_soccer_runner", "passing_bystander"):
                entries.append(
                    (100, (-30 + 3 * t, 30 if case == "passing_bystander" else 39), "running", None)
                )
        for gid, xy, activity, group in entries:
            segment = 1 if gid == 101 else 0
            o = Observation(gid, segment, "wide", f"wide_{gid}", xy, xy, 0.2)
            people.append(o)
            truth[frame, gid] = (activity, group)
        views.append(people)
        if entries and entries[0][2] == "soccer":
            for team in range(2 if case == "two_soccer_groups" else 1):
                owner_index = team * 6 + (0 if int(t / 1.5) % 2 == 0 else 3)
                owner = people[owner_index]
                if not (case == "missing_ball" and 20 <= t < 20.4):
                    balls.append(
                        BallObservation(
                            t,
                            f"synthetic-ball-{team}",
                            owner.xy[0],
                            owner.xy[1],
                            "wide",
                            0.95,
                            True,
                        )
                    )
    data = dict(
        start=0.0,
        end=end,
        fps=fps,
        frame_count=n,
        ambiguity={},
        observed={i: {o.global_id: o for o in people} for i, people in enumerate(views)},
        mapping={"sync": {"verified_by_event": True}},
    )
    zone = {"contour": np.array([[0, 0], [100, 0], [100, 68], [0, 68]], np.float32)}
    return data, views, zone, truth, balls


def run_case(case, cfg, variants=VARIANTS):
    data, views, zone, truth, balls = fixture(case)
    reference = list(
        decisions(
            data,
            views,
            zone,
            load_json(SNAPSHOT / "activity_settings.json"),
            policy_for("combined"),
        )
    )
    results = {}
    for variant in variants:
        started = time.perf_counter()
        result = analyze_variant(data, reference, cfg, variant, balls)
        metric = score_synthetic(result, truth)
        metric["compute_s"] = time.perf_counter() - started
        metric["group_events"] = list(reference[-1]["events"])
        if case == "split_merge":
            split = [e["time_s"] for e in reference[-1]["events"] if e["event"] == "split"]
            merge = [e["time_s"] for e in reference[-1]["events"] if e["event"] == "merge"]
            metric["split_delay_s"] = split[0] - 19 if split else None
            metric["merge_delay_s"] = merge[0] - 46 if merge else None
        results[variant] = (result, metric)
    return data, reference, truth, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    args.out.mkdir(parents=True)
    cfg = load_json(Path(__file__).with_name("settings.json"))
    metrics = {}
    for case in CASES:
        _, _, _, results = run_case(case, cfg)
        metrics[case] = {v: m for v, (_, m) in results.items()}
        print(case, {v: round(m["macro_f1"], 3) for v, (_, m) in results.items()}, flush=True)
    (args.out / "synthetic_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
