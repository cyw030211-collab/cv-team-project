"""Optional independent YOLO ball candidates; never changes person tracking.

Run with an environment containing ultralytics/torch. Generic COCO detections
are candidates, not validated ball trajectories or ground-plane evidence.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ball import project_candidate


class CandidateTracker:
    """Conservative short pixel tracklets, with no interpolation over misses."""

    def __init__(self, max_gap_s=0.6, max_pixel_speed=600.0):
        self.max_gap_s = max_gap_s
        self.max_pixel_speed = max_pixel_speed
        self.previous = {}
        self.next_id = 1

    def update(self, t, xy):
        previous = {k: v for k, v in self.previous.items() if 0 < t - v[0] <= self.max_gap_s}
        names = list(previous)
        costs = np.full((len(names), len(xy)), 1e9)
        for i, name in enumerate(names):
            before_t, before = previous[name]
            for j, point in enumerate(xy):
                distance = float(np.linalg.norm(np.subtract(before, point)))
                if distance <= self.max_pixel_speed * (t - before_t):
                    costs[i, j] = distance
        linked = {}
        if costs.size:
            ii, jj = linear_sum_assignment(costs)
            for i, j in zip(ii, jj, strict=True):
                # Ambiguous crossing candidates start new tracklets.
                alternatives = np.r_[np.delete(costs[i], j), np.delete(costs[:, j], i)]
                if costs[i, j] < 1e9 and (
                    not len(alternatives) or alternatives.min() - costs[i, j] >= 10
                ):
                    linked[int(j)] = names[i]
        current, ids = {}, []
        for j, point in enumerate(xy):
            name = linked.get(j)
            if name is None:
                name = f"candidate-{self.next_id:05d}"
                self.next_id += 1
            current[name] = (t, point)
            ids.append(name)
        self.previous = current
        return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--camera", choices=("wide", "zoom"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--sync-scale", type=float, default=1.0)
    parser.add_argument("--sync-offset-s", type=float, default=0.0)
    args = parser.parse_args()
    if args.out.exists() or not args.video.is_file() or not args.weights.is_file():
        parser.error("Use existing local video/weights and a new output directory")
    if args.stride < 1 or args.imgsz < 32 or not 0 < args.confidence <= 1 or args.sync_scale <= 0:
        parser.error("Invalid stride, image size, confidence or sync scale")
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    classes = [i for i, name in model.names.items() if name == "sports ball"]
    if not classes:
        parser.error("The model has no sports ball class")
    calibration = json.loads(args.calibration.read_text(encoding="utf-8-sig"))
    h = calibration[f"H_{args.camera}_to_world"]
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        parser.error("Video could not be opened")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if calibration["reference_sizes"][args.camera] != [width, height]:
        cap.release()
        parser.error("Calibration reference size does not match video")
    args.out.mkdir(parents=True, exist_ok=False)
    writer = cv2.VideoWriter(
        str(args.out / "ball_candidates.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / args.stride,
        (min(1280, width), round(height * min(1280, width) / width) // 2 * 2),
    )
    if not writer.isOpened():
        raise RuntimeError("Candidate video encoder unavailable")
    tracker = CandidateTracker(max_gap_s=2 * args.stride / fps)
    observations, sampled = [], 0
    index = 0
    started = time.perf_counter()
    try:
        while cap.grab():
            if index % args.stride:
                index += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(f"Decode failed at frame {index}")
            source_t = index / fps
            t = source_t * args.sync_scale + args.sync_offset_s
            prediction = model.predict(
                frame,
                classes=classes,
                conf=args.confidence,
                imgsz=args.imgsz,
                device="cpu",
                verbose=False,
            )[0]
            boxes = prediction.boxes.xyxy.cpu().numpy()
            scores = prediction.boxes.conf.cpu().numpy()
            points = [
                ((float(x1) + float(x2)) / 2, (float(y1) + float(y2)) / 2)
                for x1, y1, x2, y2 in boxes
            ]
            ids = tracker.update(source_t, points)
            for point, score, bid, box in zip(points, scores, ids, boxes, strict=True):
                x, y, valid = project_candidate(point, h)
                observations.append(
                    dict(
                        time_s=t,
                        ball_id=bid,
                        x_m=x,
                        y_m=y,
                        camera=args.camera,
                        confidence=float(score),
                        ground_validated=False,
                        source_time_s=source_t,
                        source_frame=index,
                        pixel_x=point[0],
                        pixel_y=point[1],
                        status="unreviewed_yolo_candidate",
                    )
                )
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 255), 3)
                cv2.putText(
                    frame,
                    f"{bid} {score:.2f}",
                    (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 180, 255),
                    2,
                )
            cv2.putText(
                frame,
                "UNVALIDATED ball candidates | ground/identity review required",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 180, 255),
                2,
            )
            out_w = min(1280, width)
            out_h = round(height * out_w / width) // 2 * 2
            writer.write(cv2.resize(frame, (out_w, out_h)))
            sampled += 1
            if sampled % 20 == 0:
                print(f"Sampled {sampled} frames, {len(observations)} candidates", flush=True)
            index += 1
    finally:
        cap.release()
        writer.release()
    fields = (
        "time_s",
        "ball_id",
        "x_m",
        "y_m",
        "camera",
        "confidence",
        "ground_validated",
        "source_time_s",
        "source_frame",
        "pixel_x",
        "pixel_y",
        "status",
    )
    with (args.out / "ball_candidates.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=fields)
        csv_writer.writeheader()
        csv_writer.writerows(observations)
    report = dict(
        video=str(args.video),
        weights=str(args.weights),
        camera=args.camera,
        sampled_frames=sampled,
        decoded_source_frames=index,
        candidate_rows=len(observations),
        candidate_tracklet_ids=len({r["ball_id"] for r in observations}),
        validated_ground_ball_rows=0,
        stride=args.stride,
        imgsz=args.imgsz,
        confidence=args.confidence,
        source_fps=fps,
        sync_scale=args.sync_scale,
        sync_offset_s=args.sync_offset_s,
        elapsed_s=time.perf_counter() - started,
        actual_ball_count=None,
        limitation=(
            "Generic ball-class candidates; no validated ball identities, "
            "ground contact, or possession claims."
        ),
    )
    (args.out / "detection_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
