"""Walk/run action estimates for track observations; no social-group inference."""

import argparse
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

from baseline_bridge import Observation
from movement import Movement
from paired_context import read_csv, write_csv


def classify_track_rows(rows, settings):
    selected = [
        dict(r)
        for r in rows
        if r["approximate_region"] == "track" and str(r["within_analysis_time"]).lower() == "true"
    ]
    selected.sort(key=lambda r: float(r["time_s"]))
    movement = Movement(settings, sync_verified=False)
    result = []
    for t, values in groupby(selected, key=lambda r: float(r["time_s"])):
        batch = list(values)
        people = []
        for row in batch:
            xy = (float(row["x_m"]), float(row["y_m"]))
            people.append(
                Observation(row["local_key"], 0, row["camera"], row["local_key"], xy, xy, None)
            )
        features = movement.update(t, people)
        for row in batch:
            f = features[(row["local_key"], 0)]
            action = f["action"] if f["history_s"] >= settings["action_window_s"] else "unknown"
            result.append(
                dict(
                    row,
                    track_action=action,
                    estimated_speed_mps=f["speed_mps"],
                    action_basis="unvalidated_pitch_plane_speed_estimate",
                )
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", type=Path, default=Path(__file__).with_name("settings.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    cfg = json.loads(args.settings.read_text(encoding="utf-8-sig"))
    result = classify_track_rows(read_csv(args.context / "outside_pitch_observations.csv"), cfg)
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(
        args.out / "track_actions.csv",
        result,
        list(result[0]) if result else ["local_key", "track_action"],
    )
    summary = dict(
        action_counts=dict(Counter(r["track_action"] for r in result)),
        stop_mps=cfg["stop_mps"],
        run_mps=cfg["run_mps"],
        coordinates_validated=False,
        social_groups_inferred=False,
        note=(
            "Walk/run are local-tracklet motion estimates; "
            "stationary and insufficient observations remain separate."
        ),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
