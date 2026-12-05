"""Find sports-ball observations on the original Wide and Zoom video frames."""

import argparse
import csv
import json
import math
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
BALL_CLASS = 32
PITCH_MARGIN_PX = 12
FIELDS = (
    "camera",
    "frame_id",
    "timestamp",
    "sync_timestamp",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pitch_outline(calibration, camera):
    homography = np.asarray(calibration[f"H_{camera}_to_world"], dtype=float)
    corners = np.asarray(calibration["regions"]["soccer"], dtype=float)
    pixels = cv2.perspectiveTransform(corners[None], np.linalg.inv(homography))[0]
    if not np.isfinite(pixels).all():
        raise ValueError("Pitch boundary cannot be projected into this camera")
    return pixels.astype(np.float32)


def pitch_views(outline, width, height):
    """Crop two overlapping views so the ball occupies more model input pixels."""
    left, top = np.floor(outline.min(axis=0) - (72, 65)).astype(int)
    right, bottom = np.ceil(outline.max(axis=0) + (72, 55)).astype(int)
    left, right = np.clip([left, right], 0, width)
    top, bottom = np.clip([top, bottom], 0, height)
    if right - left < 32 or bottom - top < 32:
        raise ValueError("Pitch boundary falls outside this camera")
    tile_width = round((right - left) * 0.59)
    return [(left, top, left + tile_width, bottom), (right - tile_width, top, right, bottom)]


def detect_balls(model, frame, views, confidence, device):
    boxes, scores = [], []
    for left, top, right, bottom in views:
        result = model.predict(
            frame[top:bottom, left:right],
            classes=[BALL_CLASS],
            imgsz=1280,
            conf=confidence,
            device=device,
            verbose=False,
        )[0]
        for box, score in zip(
            result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), strict=True
        ):
            x1, y1, x2, y2 = box
            boxes.append([x1 + left, y1 + top, x2 - x1, y2 - y1])
            scores.append(score)
    keep = np.asarray(cv2.dnn.NMSBoxes(boxes, scores, confidence, 0.4), dtype=int).reshape(-1)
    return [(scores[i], x, y, x + w, y + h) for i in keep for x, y, w, h in (boxes[i],)]


def capture(path, stack):
    cap = cv2.VideoCapture(str(path))
    stack.callback(cap.release)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    return cap


def near_pitch(outline, x, y):
    return cv2.pointPolygonTest(outline, (x, y), True) >= -PITCH_MARGIN_PX


def draw_candidate(frame, x, y, score):
    color = (245, 95, 247)
    cv2.circle(frame, (round(x), round(y)), 12, color, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"BALL {score:.2f}",
        (round(x + 13), max(18, round(y - 10))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        color,
        2,
        cv2.LINE_AA,
    )


def analyze_camera(camera, model, detections, output, calibration, sync, args):
    source = detections / camera
    metadata = read_json(source / f"{camera}_metadata.json")
    if metadata["status"] != "completed_decode":
        raise ValueError(f"{camera}: complete the person detection pass first")
    width, height, fps = metadata["width"], metadata["height"], metadata["fps"]
    if calibration["reference_sizes"][camera] != [width, height]:
        raise ValueError(f"{camera}: calibration does not match the source resolution")
    outline = pitch_outline(calibration, camera)
    views = pitch_views(outline, width, height)
    fps_out = fps / args.stride
    counts = dict(
        source_frames=0, sampled_frames=0, frames_with_candidates=0, candidates=0, outside_pitch=0
    )
    video = output / f"{camera}_ball_detected.mp4"
    table = output / f"{camera}_ball_observations.csv"
    partial_video = video.with_suffix(".partial.mp4")
    partial_csv = table.with_suffix(".partial.csv")
    with ExitStack() as stack:
        raw = capture(metadata["source"], stack)
        overlay = capture(source / f"{camera}_detected.mp4", stack)
        writer = cv2.VideoWriter(
            str(partial_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (width, height)
        )
        stack.callback(writer.release)
        if not writer.isOpened():
            raise RuntimeError(f"Cannot write video: {partial_video}")
        handle = stack.enter_context(partial_csv.open("w", newline="", encoding="utf-8"))
        csv_out = csv.DictWriter(handle, fieldnames=FIELDS)
        csv_out.writeheader()
        last_time = -1.0
        while raw.grab():
            if not overlay.grab():
                raise ValueError(f"{camera}: person overlay ended before the source")
            frame_id = counts["source_frames"]
            counts["source_frames"] += 1
            if frame_id % args.stride:
                continue
            decoded, frame = raw.retrieve()
            annotated, display = overlay.retrieve()
            if not decoded or not annotated:
                raise RuntimeError(f"{camera}: cannot decode frame {frame_id}")
            time = raw.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(time) or time <= last_time:
                time = max(frame_id / fps, last_time + args.stride / fps)
            last_time = time
            display_time = time if camera == "wide" else sync["scale"] * time + sync["offset_s"]
            balls = detect_balls(model, frame, views, args.conf, args.device)
            accepted = 0
            for score, x1, y1, x2, y2 in balls:
                x, y = (x1 + x2) / 2, (y1 + y2) / 2
                if not near_pitch(outline, x, y):
                    counts["outside_pitch"] += 1
                    continue
                csv_out.writerow(
                    dict(
                        camera=camera,
                        frame_id=frame_id,
                        timestamp=time,
                        sync_timestamp=display_time,
                        confidence=score,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        center_x=x,
                        center_y=y,
                    )
                )
                draw_candidate(display, x, y, score)
                accepted += 1
            writer.write(display)
            counts["sampled_frames"] += 1
            counts["frames_with_candidates"] += bool(accepted)
            counts["candidates"] += accepted
            if counts["sampled_frames"] % 60 == 0:
                print(
                    f"{camera}: {frame_id + 1}/{metadata['processed_frames']} source frames, "
                    f"{counts['frames_with_candidates']} frames with ball candidates",
                    flush=True,
                )
    if counts["source_frames"] != metadata["processed_frames"]:
        raise ValueError(f"{camera}: detected video and source frame counts differ")
    partial_video.replace(video)
    partial_csv.replace(table)
    return dict(counts, video_fps=fps_out, source=metadata["source"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", choices=("wide", "zoom", "both"), default="both")
    parser.add_argument("--model", type=Path, default=ROOT / "yolo11m.pt")
    parser.add_argument("--device")
    parser.add_argument("--conf", type=float, default=0.18)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    if not 0 < args.conf < 1 or args.stride < 1:
        parser.error("Select a confidence between 0 and 1 and a positive stride")
    map_dir = args.detections / "final/map"
    calibration = read_json(map_dir / "world_calibration.json")
    sync = read_json(map_dir / "global_id_mapping.json")["sync"]
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    model = YOLO(str(args.model), task="detect")
    cameras = ("wide", "zoom") if args.camera == "both" else (args.camera,)
    results = {}
    for camera in cameras:
        results[camera] = analyze_camera(
            camera, model, args.detections, args.output, calibration, sync, args
        )
    (args.output / "ball_summary.json").write_text(
        json.dumps(
            dict(
                class_id=BALL_CLASS,
                confidence_threshold=args.conf,
                sample_stride=args.stride,
                position_format="image pixels",
                pitch_margin_px=PITCH_MARGIN_PX,
                zoom_clock=sync,
                cameras=results,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
