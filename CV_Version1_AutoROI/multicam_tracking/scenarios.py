"""Reproducible labelled counterexamples; synthetic accuracy is never real accuracy."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import write_csv
from .evaluation import accuracy
from .legacy import run as run_legacy
from .manager import Manager, Observation, Settings

NAMES = (
    "same_person",
    "nearby_people",
    "crossing",
    "camera_dropout",
    "handoff",
    "same_uniform",
    "local_id_churn",
    "time_coordinate_error",
    "birth_spam",
)


def scenario(name, seed=0, frames=100, fps=10):
    rng = np.random.default_rng(seed)
    batches = defaultdict(list)
    truth = []
    legacy = []
    npeople = 2 if name in ("nearby_people", "crossing", "same_uniform") else 1
    for frame in range(frames):
        t = frame / fps
        for person in range(npeople):
            if name == "crossing":
                xy = np.array([10 + t * (1 if person == 0 else -1) + (10 if person else 0), 25.0])
            elif name in ("nearby_people", "same_uniform"):
                xy = np.array([10 + 0.35 * t + person * 0.8, 25 + person * 0.2])
            else:
                xy = np.array([10 + 0.6 * t, 25.0])
            truth.append(dict(frame=frame, time_s=t, gt_id=str(person + 1), x_m=xy[0], y_m=xy[1]))
            for camera in ("wide", "zoom"):
                if name == "camera_dropout" and camera == "zoom" and 30 <= frame < 55:
                    continue
                if name == "handoff" and (
                    (camera == "wide" and frame >= 50) or (camera == "zoom" and frame < 50)
                ):
                    continue
                chunk = frame // 8 if name == "local_id_churn" else 0
                key = f"{camera}_{person + 1 + chunk * 10}"
                measured = xy + rng.normal(0, 0.035, 2)
                if name == "time_coordinate_error" and camera == "zoom":
                    measured += np.array([2.6, 0])
                R = np.diag([0.20**2, 0.25**2])
                embedding = np.zeros(8)
                embedding[0 if name in ("crossing", "same_uniform") else person] = 1
                hsv = np.ones(32) / 32
                raw = dict(
                    camera=camera,
                    key=key,
                    frame_id=frame,
                    timestamp=t,
                    sync_timestamp=t,
                    t=t,
                    x=float(measured[0]),
                    y=float(measured[1]),
                    R=R,
                    confidence=0.9,
                    kept=1,
                    position_uncertainty=0.25,
                    roi_distance=0.0,
                    team="Unknown",
                    hsv_hist=" ".join(map(str, hsv)),
                    foot_x=float(measured[0] * 10),
                    foot_y=float(measured[1] * 10),
                    bbox_height=80,
                    box=[
                        measured[0] * 10 - 10,
                        measured[1] * 10 - 80,
                        measured[0] * 10 + 10,
                        measured[1] * 10,
                    ],
                    truth_id=str(person + 1),
                    embedding=embedding,
                )
                obs = Observation(
                    camera, key, t, measured, R, 0.9, np.array([0.6, 0]), embedding, hsv, raw
                )
                batches[frame].append(obs)
                legacy.append(raw)
        if name == "birth_spam" and frame % 10 in (0, 1):
            key = f"wide_ghost{frame // 10}"
            xy = np.array([50 + (frame // 10) * 3, 40.0])
            hsv = np.ones(32) / 32
            raw = dict(
                camera="wide",
                key=key,
                frame_id=frame,
                timestamp=t,
                sync_timestamp=t,
                t=t,
                x=float(xy[0]),
                y=float(xy[1]),
                R=np.eye(2) * 0.04,
                confidence=0.3,
                kept=1,
                position_uncertainty=0.2,
                roi_distance=0.0,
                team="Unknown",
                hsv_hist=" ".join(map(str, hsv)),
                foot_x=float(xy[0] * 10),
                foot_y=400.0,
                bbox_height=80,
                box=[xy[0] * 10 - 10, 320, xy[0] * 10 + 10, 400],
                truth_id="",
                embedding=None,
            )
            batches[frame].append(Observation("wide", key, t, xy, np.eye(2) * 0.04, 0.3, raw=raw))
            legacy.append(raw)
    return batches, truth, legacy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    args.out.mkdir(parents=True)
    table = []
    cfg = dict(tracklet_gap_s=0.45, tracklet_long_gap_s=2.0, association_gate_m=1.2, buffer_m=0.5)
    for name in NAMES:
        for seed in args.seeds:
            batches, truth, legacy = scenario(name, seed)
            for method in ("Baseline", "A", "B", "C", "D"):
                start = time.perf_counter()
                if method in ("Baseline", "A", "C"):
                    rows, _, assignments, _, _, _ = run_legacy(legacy, 0, 9.9, 10, cfg, method)
                else:
                    settings = Settings(
                        metric="mahalanobis" if method == "D" else "euclidean",
                        reid=method == "D",
                        fuse=method == "D",
                        sync_status="unknown" if name == "time_coordinate_error" else "verified",
                    )
                    manager = Manager(settings)
                    for frame in range(100):
                        manager.step(batches[frame], frame, frame / 10)
                    rows, _, assignments, _ = manager.finalize()
                elapsed = time.perf_counter() - start
                metric = accuracy(rows, truth, assignments)
                table.append(
                    dict(scenario=name, seed=seed, method=method, seconds=elapsed, **metric)
                )
            print(name, "seed", seed, flush=True)
    write_csv(args.out / "metrics.csv", table)
    (args.out / "metrics.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print("SYNTHETIC EVALUATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
