"""Run independent activity ablations without changing saved team outputs."""

import argparse
import csv
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import scipy

from ball import load_balls
from baseline_bridge import SNAPSHOT, contains, load_source, reference_series
from engine import VARIANTS, analyze_variant
from evaluation import descriptive, speed_comparison
from movement import validate_settings
from spatial import Renderer, occupancy, save_image


def write_csv(path, rows, columns=()):
    fields = list(dict.fromkeys(k for r in rows for k in r)) or list(columns)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    module = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=module.parent / "output/improved")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", type=Path, default=module / "settings.json")
    parser.add_argument("--zones", type=Path)
    parser.add_argument("--ball-csv", type=Path)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--soccer-policy", choices=("strict", "pitch-context"), default="strict")
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument(
        "--soccer-settings", type=Path, default=module / "soccer_context_settings.json"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists; choose a new --out directory")
    source_file = args.source / "map/final_tracks.csv"
    source_digest = hashlib.sha256(source_file.read_bytes()).hexdigest()
    cfg = json.loads(args.settings.read_text(encoding="utf-8-sig"))
    validate_settings(cfg)
    soccer_cfg = (
        json.loads(args.soccer_settings.read_text(encoding="utf-8-sig"))
        if args.soccer_policy == "pitch-context"
        else None
    )
    supplied_balls = load_balls(args.ball_csv)
    data, zones, zone_cfg = load_source(args.source, args.zones)
    balls = [b for b in supplied_balls if data["start"] <= b.time_s <= data["end"]]
    cv2.setNumThreads(2)
    t0 = time.perf_counter()
    spatial, reference = reference_series(data, zones, zone_cfg)
    reference_s = time.perf_counter() - t0
    # The original activity-only and combined policies remain separately reviewable.
    from activity import decisions
    from dataset import load_json

    pitch = [v["assigned"].get("soccer", []) for v in spatial["views"]]
    original = list(
        decisions(data, pitch, zones["soccer"], load_json(SNAPSHOT / "activity_settings.json"))
    )
    args.out.mkdir(parents=True, exist_ok=False)
    original_summary = {}
    for name, series in (("original_activity", original), ("combined_policy", reference)):
        write_csv(
            args.out / f"{name}_per_frame.csv",
            [
                dict(
                    frame=r["frame"],
                    time_s=r["time_s"],
                    decision=r["decision"],
                    reason=r["reason"],
                    groups=len(r["groups"]),
                    members=";".join(
                        n + ":" + " ".join(str(o.global_id) for o in g)
                        for n, g in r["groups"].items()
                    ),
                )
                for r in series
            ],
        )
        write_json(args.out / f"{name}_evidence.json", series[-1]["windows"])
        original_summary[name] = dict(
            layout_counts=dict(Counter(r["decision"] for r in series)),
            reason_counts=dict(Counter(r["reason"] for r in series)),
            event_counts=dict(Counter(e["event"] for e in series[-1]["events"])),
        )
    write_csv(args.out / "original_spatial_clusters.csv", spatial["clusters"])
    renderer = Renderer(data, zones)
    summary = {}
    total_rows = sum(len(frame) for frame in data["observed"].values())
    for variant in args.variants:
        start = time.perf_counter()
        result = analyze_variant(
            data,
            reference,
            cfg,
            variant,
            balls,
            soccer_context=soccer_cfg if variant == "D" else None,
        )
        elapsed = time.perf_counter() - start
        dest = args.out / variant
        dest.mkdir()
        grid, region, overlap, exchange = occupancy(result, cfg, data, zones, contains)
        for file, rows, columns in (
            ("people", result["people"], ("frame", "global_id", "activity")),
            ("groups", result["groups"], ("frame", "cluster_id", "activity")),
            (
                "candidate_groups",
                result["candidate_groups"],
                (
                    "frame",
                    "time_s",
                    "candidate_id",
                    "status",
                    "reason",
                    "member_ids",
                    "observed_ids",
                ),
            ),
            ("timeline", result["timeline"], ("frame", "observed_ids")),
            ("events", result["events"], ("time_s", "event", "from_ids", "to_ids", "reason")),
            ("occupancy", grid, ("activity", "x_min_m", "y_min_m", "person_s")),
            ("zones", region, ("zone", "available", "person_s")),
            ("overlap", overlap, ("activity_a", "activity_b", "same_cell_area_time_m2_s")),
            (
                "group_duration_exchange",
                exchange,
                ("frame", "cluster_id", "duration_s", "member_exchange_fraction"),
            ),
            ("ball_ownership", result["ball_rows"], ("time_s", "ball_id", "owner_key", "status")),
            ("ball_transfers", result["transfers"], ("time_s", "ball_id", "from_key", "to_key")),
            ("context_events", result["context_events"], ("time_s", "event", "cluster_id")),
        ):
            write_csv(dest / f"{file}.csv", rows, columns)
        summary[variant] = descriptive(result, elapsed, total_rows)
        summary[variant]["soccer_policy"] = args.soccer_policy if variant == "D" else "strict"
        summary[variant]["ball_evidence_status"] = (
            "provided"
            if any(b.ground_validated for b in balls) and VARIANTS[variant][2]
            else "unavailable"
            if VARIANTS[variant][2]
            else "disabled"
        )
        summary[variant]["observed_occupancy_person_s"] = sum(r["person_s"] for r in grid)
        save_image(
            dest / "activity_map.png",
            renderer.render_grid(grid, f"{variant} | observed activity cells (2m grid)"),
        )
        if variant == "D":
            save_image(
                dest / "density_heatmap.png",
                renderer.render_grid(grid, "Observed ID seconds per grid cell", heat=True),
            )
            for activity in (
                "soccer",
                "running",
                "walking",
                "other_group",
                "individual_dwell",
                "unknown",
            ):
                save_image(
                    dest / f"{activity}_map.png",
                    renderer.render_grid(
                        [r for r in grid if r["activity"] == activity],
                        f"Observed cells | {activity}",
                    ),
                )
            if not args.no_video:
                renderer.video(result, dest / "activity_top_view.mp4", data, cfg["grid_m"])
            with source_file.open(encoding="utf-8-sig", newline="") as stream:
                summary[variant]["speed_comparison"] = speed_comparison(
                    list(csv.DictReader(stream)), result
                )
    audit = dict(
        source_csv_sha256=source_digest,
        input_source=str(args.source.resolve()),
        source_status_rows=data["states"],
        invalid_source_observations=data["invalid_observations"],
        saved_sync=data["mapping"]["sync"],
        source_reference_compute_s=reference_s,
        original_reference=original_summary,
        settings=cfg,
        soccer_context_settings=soccer_cfg,
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            opencv=cv2.__version__,
        ),
        ablations=summary,
        ball_rows_supplied=len(balls),
        ball_rows_outside_analysis=len(supplied_balls) - len(balls),
        validated_ground_ball_rows=sum(b.ground_validated for b in balls),
        actual_people_count=None,
        limitations=[
            "No real activity/group labels: no real precision, recall or F1.",
            "Detected Global IDs can include ID switches and duplicates; "
            "they are not actual people counts.",
            "Source camera synchronization is unverified unless verified_by_event is true.",
            "Unavailable track/court geometry cannot support track/court usage claims.",
            "Ball evidence requires validated ground projection, IDs, timestamps "
            "and compatible camera synchronization.",
        ],
        zones=[dict(id=k, available=z["available"], reason=z["source"]) for k, z in zones.items()],
    )
    if hashlib.sha256(source_file.read_bytes()).hexdigest() != source_digest:
        raise RuntimeError("Input data changed during analysis")
    write_json(args.out / "comparison.json", audit)
    write_json(args.out / "settings_used.json", cfg)
    print(
        json.dumps(
            dict(
                out=str(args.out),
                measured_rows=total_rows,
                variants={
                    k: dict(
                        abstention=v["abstention_fraction"],
                        groups=v["group_assigned_rows"],
                        seconds=v["elapsed_s"],
                    )
                    for k, v in summary.items()
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
