"""Audit cached paired-video sources and retain unvalidated outside-pitch observations."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from ball import project_candidate
from detect_ball import CandidateTracker
from stadium_background import StadiumBackground


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records, fields):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def layout_region(x, y, layout):
    for i, (x1, x2, y1, y2) in enumerate(layout["basketball"], 1):
        if x1 <= x <= x2 and y1 <= y <= y2:
            return f"basketball_{i}"
    track = layout["track"]
    left, right = track["straight_centers_x_m"]
    dx, dy = max(left - x, 0, x - right), y - track["center_y_m"]
    inner = (dx / track["inner_radii_m"][0]) ** 2 + (dy / track["inner_radii_m"][1]) ** 2
    outer = (dx / track["outer_radii_m"][0]) ** 2 + (dy / track["outer_radii_m"][1]) ** 2
    return "track" if outer <= 1 and inner >= 1 else "outside_saved_facilities"


def prepare(detections, out):
    if out.exists():
        raise FileExistsError(f"Choose a new context directory: {out}")
    mapping = json.loads(
        (detections / "final/map/global_id_mapping.json").read_text(encoding="utf-8")
    )
    cal = json.loads((detections / "final/map/world_calibration.json").read_text(encoding="utf-8"))
    layout = StadiumBackground(cal).layout
    source_report, projected, balls, source_hashes = {}, [], [], {}
    start, end, fps = mapping["start_s"], mapping["end_s"], mapping["fps"]
    for camera in ("wide", "zoom"):
        meta = json.loads(
            (detections / camera / f"{camera}_metadata.json").read_text(encoding="utf-8")
        )
        video = Path(meta["source"])
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open {video}")
            source_fps = cap.get(cv2.CAP_PROP_FPS)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
            if total != meta["processed_frames"] or size != cal["reference_sizes"][camera]:
                raise ValueError("Cached tracking does not cover the matching input video")
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Cannot decode source reference")
        finally:
            cap.release()
        reference = cv2.imdecode(
            np.fromfile(detections / camera / f"{camera}_reference.png", np.uint8), cv2.IMREAD_COLOR
        )
        correlation = float(
            np.corrcoef(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).ravel(),
                cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).ravel(),
            )[0, 1]
        )
        if correlation < 0.98:
            raise ValueError("Saved reference differs from the selected source scene")
        source_report[camera] = dict(
            video=str(video.resolve()),
            frames=total,
            fps=source_fps,
            size=size,
            sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
            reference_gray_correlation=correlation,
            detector_model=meta["model"],
            detector_imgsz=meta["imgsz"],
            cached_rows_reused=True,
        )
        for relative in (
            f"{camera}/{camera}_raw_tracks.csv",
            f"final/world_tracks/{camera}_rejected_tracks.csv",
        ):
            path = detections / relative
            source_hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        rejected = read_csv(detections / f"final/world_tracks/{camera}_rejected_tracks.csv")
        for r in rejected:
            if r["reason"] != "outside_soccer_field":
                continue
            t, x, y = float(r["sync_timestamp"]), float(r["x"]), float(r["y"])
            if not all(math.isfinite(v) for v in (t, x, y)):
                continue
            index = round((t - start) * fps)
            projected.append(
                dict(
                    camera=camera,
                    source_frame=int(r["frame_id"]),
                    source_timestamp=float(r["timestamp"]),
                    time_s=t,
                    analysis_frame=index,
                    local_key=r["key"],
                    global_id=mapping["mapping"].get(r["key"], ""),
                    x_m=x,
                    y_m=y,
                    confidence=float(r["confidence"]),
                    approximate_region=layout_region(x, y, layout),
                    within_analysis_time=start <= t <= end,
                    projection_status="unvalidated_pitch_plane_extrapolation",
                    activity="unknown",
                )
            )
        ball_file = detections / f"ball/{camera}_ball_observations.csv"
        if ball_file.exists():
            source_hashes[str(ball_file.relative_to(detections))] = hashlib.sha256(
                ball_file.read_bytes()
            ).hexdigest()
            by_frame = defaultdict(list)
            for r in read_csv(ball_file):
                by_frame[int(r["frame_id"])].append(r)
            tracker = CandidateTracker(max_gap_s=4 / source_fps)
            for index in range(0, total, 2):
                batch = by_frame[index]
                xy = [(float(r["center_x"]), float(r["center_y"])) for r in batch]
                ids = tracker.update(index / source_fps, xy)
                for r, point, identity in zip(batch, xy, ids, strict=True):
                    x, y, _ = project_candidate(point, cal[f"H_{camera}_to_world"])
                    balls.append(
                        dict(
                            time_s=float(r["sync_timestamp"]),
                            ball_id=f"{camera}-{identity}",
                            x_m=x,
                            y_m=y,
                            camera=camera,
                            confidence=float(r["confidence"]),
                            ground_validated=False,
                        )
                    )
    out.mkdir(parents=True, exist_ok=False)
    write_csv(
        out / "outside_pitch_observations.csv",
        projected,
        list(projected[0]) if projected else ["camera", "local_key", "x_m", "y_m"],
    )
    write_csv(
        out / "ball_metric_candidates.csv",
        balls,
        ["time_s", "ball_id", "x_m", "y_m", "camera", "confidence", "ground_validated"],
    )
    report = dict(
        cameras=source_report,
        clock=mapping["sync"],
        start_s=start,
        end_s=end,
        analysis_fps=fps,
        source_hashes=source_hashes,
        outside_projection_rows=len(projected),
        approximate_region_counts=dict(Counter(r["approximate_region"] for r in projected)),
        ball_candidate_rows=len(balls),
        validated_ball_rows=0,
        limitations=[
            "Outside-pitch locations extrapolate the pitch plane; "
            "facility membership is approximate.",
            "Separate local tracklets and Global IDs are not actual people counts.",
            "Camera synchronization has not been verified by a common event.",
            "Ball class candidates are not validated ground-ball interactions.",
        ],
    )
    (out / "sources.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=True, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.detections, args.out)


if __name__ == "__main__":
    main()
