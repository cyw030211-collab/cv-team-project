"""Compare independent OpenCV scales and YOLO resolutions on identical ROI video frames."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import roi_yolo_merge as pipeline
import torch
from roi_analysis import (
    BALL_CLASS_ID,
    DETECTION_COLUMNS,
    PERSON_CLASS_ID,
    PersonTracker,
    RunMetrics,
    detection_row,
    draw_detections,
    foot_inside,
    infer_region,
    validate_settings,
)
from ultralytics import YOLO

DEFAULT_SIZES = {
    "football": [960, 1920, 2560],
    "track": [960, 1280, 1536],
    "basketball": [960, 1280],
}


def load_labels(path):
    if path is None:
        return {}
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    if content.get("coordinate_system") != "original_video_pixels" or not isinstance(
        content.get("frames"), dict
    ):
        raise ValueError("Labels must declare original_video_pixels and contain a frames object")
    for frame_index, items in content["frames"].items():
        if int(frame_index) < 0 or not isinstance(items, list):
            raise ValueError(
                "Labels require nonnegative, zero-based frame numbers and lists of boxes"
            )
        for item in items:
            box = np.asarray(item["bbox"], dtype=float)
            if (
                box.shape != (4,)
                or not np.isfinite(box).all()
                or box[2] <= box[0]
                or box[3] <= box[1]
            ):
                raise ValueError(f"Invalid label box at frame {frame_index}")
    return content["frames"]


def save_image(path, frame):
    ok, encoded = cv.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    path.write_bytes(encoded.tobytes())


def panel(frame, title):
    height, width = frame.shape[:2]
    factor = min(640 / width, 320 / height)
    resized = cv.resize(frame, (max(1, round(width * factor)), max(1, round(height * factor))))
    canvas = np.full((360, 640, 3), 35, np.uint8)
    canvas[40 : 40 + resized.shape[0], : resized.shape[1]] = resized
    cv.putText(canvas, title, (8, 25), cv.FONT_HERSHEY_SIMPLEX, 0.53, (255, 255, 255), 1)
    return canvas


def compare_one(model, name, scale, imgsz, origin, original_size, fps, args, labels):
    run_id = f"{name}_scale{scale:g}_imgsz{imgsz}"
    run_dir = args.output / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    video_path = pipeline.ROI_FOLDER / f"{name}.mp4"
    cap = cv.VideoCapture(str(video_path))
    writer = None
    metrics = RunMetrics()
    ball_metrics = RunMetrics()
    tracker = PersonTracker(fps)
    device = 0 if pipeline.USE_CUDA else "cpu"
    csv_file = None
    wall_started = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {video_path}")
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if abs(cap.get(cv.CAP_PROP_FPS) - fps) > 0.01 or args.start_frame + args.frames > total:
            raise ValueError(f"FPS/frame range mismatch for {video_path}: {total} frames")
        sample_index = args.sample_frame
        cap.set(cv.CAP_PROP_POS_FRAMES, sample_index)
        ok, sample_frame = cap.read()
        if not ok:
            raise ValueError(f"Sample frame {sample_index} is unavailable in {video_path}")
        # Shape/model warm-up is excluded from timed continuous-video results.
        for _ in range(2):
            sample_items, enlarged, sample_timing = infer_region(
                model,
                sample_frame,
                name,
                origin,
                original_size,
                scale,
                imgsz,
                pipeline.CONF,
                device,
                ball_confidence=pipeline.BALL_CONF,
            )
        sample_annotated = draw_detections(
            enlarged,
            sample_items,
            pipeline.REGION_COLORS,
            offset=origin[:2],
            scale=(sample_timing["sx"], sample_timing["sy"]),
        )
        save_image(run_dir / "same_frame.jpg", sample_annotated)
        cap.set(cv.CAP_PROP_POS_FRAMES, args.start_frame)
        csv_file = (run_dir / "detections.csv").open("w", newline="", encoding="utf-8-sig")
        rows = csv.writer(csv_file)
        rows.writerow(DETECTION_COLUMNS)
        wall_started = time.perf_counter()
        for frame_index in range(args.start_frame, args.start_frame + args.frames):
            started = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Unexpected end of {name} at frame {frame_index}")
            items, enlarged, timing = infer_region(
                model,
                frame,
                name,
                origin,
                original_size,
                scale,
                imgsz,
                pipeline.CONF,
                device,
                ball_confidence=pipeline.BALL_CONF,
            )
            tracker.update(items, (original_size[1], original_size[0]))
            seconds = time.perf_counter() - started
            people = [item for item in items if item["class_id"] == PERSON_CLASS_ID]
            balls = [item for item in items if item["class_id"] == BALL_CLASS_ID]
            frame_labels = labels.get(str(frame_index))
            if frame_labels is not None:
                frame_labels = [
                    item
                    for item in frame_labels
                    if item.get("class_id", PERSON_CLASS_ID) == PERSON_CLASS_ID
                    and foot_inside(item["bbox"], origin[2])
                ]
            metrics.add(frame_index, people, seconds, timing["inference_seconds"], frame_labels)
            ball_metrics.add(frame_index, balls, seconds, timing["inference_seconds"])
            for item in items:
                rows.writerow(detection_row(frame_index, fps, item, scale, imgsz))
            if args.save_videos:
                annotated = draw_detections(
                    enlarged,
                    items,
                    pipeline.REGION_COLORS,
                    offset=origin[:2],
                    scale=(timing["sx"], timing["sy"]),
                )
                height, width = annotated.shape[:2]
                if writer is None:
                    writer = cv.VideoWriter(
                        str(run_dir / "enlarged_tracking.mp4"),
                        cv.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width + width % 2, height + height % 2),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not write enlarged video for {run_id}")
                writer.write(
                    cv.copyMakeBorder(
                        annotated, 0, height % 2, 0, width % 2, cv.BORDER_CONSTANT, value=0
                    )
                )
    finally:
        cap.release()
        if writer:
            writer.release()
        if csv_file:
            csv_file.close()
    result = {
        "region": name,
        "opencv_scale": scale,
        "yolo_imgsz": imgsz,
        "sample_frame": args.sample_frame,
        "sample_detections": sum(item["class_id"] == PERSON_CLASS_ID for item in sample_items),
        "sample_balls": sum(item["class_id"] == BALL_CLASS_ID for item in sample_items),
        "mean_balls_per_frame": ball_metrics.summary()["mean_detections_per_frame"],
        "ball_detected_frame_ratio": ball_metrics.summary()["detected_frame_ratio"],
        "start_frame": args.start_frame,
        "source_fps": fps,
        "end_to_end_fps": metrics.frames / (time.perf_counter() - wall_started),
        **metrics.summary(),
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"{run_id}: mean boxes={result['mean_detections_per_frame']:.2f}, "
        f"processing FPS={result['processing_fps']:.2f}, "
        f"ID continuity proxy={result['adjacent_iou_id_consistency']}",
        flush=True,
    )
    return result, panel(
        sample_annotated,
        f"OpenCV x{scale:g} | YOLO {imgsz} | "
        f"P {result['sample_detections']} B {result['sample_balls']}",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", nargs="+", default=list(DEFAULT_SIZES))
    parser.add_argument("--sizes", action="append", default=[], metavar="REGION=SIZE,SIZE")
    parser.add_argument(
        "--scales", nargs="+", type=float, help="Compare these OpenCV scales independently of imgsz"
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--sample-frame", type=int, default=90)
    parser.add_argument(
        "--labels", type=Path, help="Optional original-coordinate ground-truth JSON"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--save-videos",
        action="store_true",
        help="Also save each setting's enlarged tracking video",
    )
    parser.add_argument(
        "--output", type=Path, default=pipeline.PROJECT_ROOT / "outputs" / "roi_comparison"
    )
    args = parser.parse_args()
    if args.frames <= 0 or args.start_frame < 0 or args.sample_frame < 0 or args.threads <= 0:
        parser.error("Frame counts/threads must be positive; frame indices must be nonnegative")
    sizes = {name: values[:] for name, values in DEFAULT_SIZES.items()}
    for override in args.sizes:
        try:
            name, values = override.split("=", 1)
            sizes[name] = list(dict.fromkeys(int(value) for value in values.split(",")))
        except ValueError:
            parser.error("Use --sizes football=960,1920,2560")
    torch.set_num_threads(args.threads)
    config = json.loads(pipeline.CONFIG_FILE.read_text(encoding="utf-8"))
    labels = load_labels(args.labels)
    original = cv.VideoCapture(str(pipeline.ORIGINAL_VIDEO))
    if not original.isOpened():
        raise RuntimeError(f"Could not open {pipeline.ORIGINAL_VIDEO}")
    original_size = (
        int(original.get(cv.CAP_PROP_FRAME_WIDTH)),
        int(original.get(cv.CAP_PROP_FRAME_HEIGHT)),
    )
    fps = original.get(cv.CAP_PROP_FPS)
    total = int(original.get(cv.CAP_PROP_FRAME_COUNT))
    original.release()
    if fps <= 0 or args.start_frame + args.frames > total or args.sample_frame >= total:
        parser.error(f"Source contains {total} frames; choose a valid comparison/sample range")
    for name in args.regions:
        if name not in config or not config[name] or name not in sizes:
            parser.error(f"No ROI polygon/input sizes for '{name}'")
        for scale in args.scales or [pipeline.REGION_SCALE.get(name, pipeline.SCALE)]:
            for size in sizes[name]:
                validate_settings(scale, size)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(pipeline.PROJECT_ROOT / pipeline.MODEL_WEIGHTS))
    results = []
    for name in args.regions:
        origin = pipeline.get_saved_crop_origin(config[name])
        comparison_rows = []
        for scale in args.scales or [pipeline.REGION_SCALE.get(name, pipeline.SCALE)]:
            row = []
            for size in sizes[name]:
                result, comparison_panel = compare_one(
                    model, name, scale, size, origin, original_size, fps, args, labels
                )
                results.append(result)
                row.append(comparison_panel)
            comparison_rows.append(np.hstack(row))
        save_image(args.output / f"{name}_same_frame_comparison.jpg", np.vstack(comparison_rows))
    summary = {
        "source": str(pipeline.ORIGINAL_VIDEO),
        "roi_config": str(pipeline.CONFIG_FILE),
        "coordinate_system": "original_video_pixels",
        "confidence": pipeline.CONF,
        "ball_confidence": pipeline.BALL_CONF,
        "metric_class": "person",
        "device": "cuda:0" if pipeline.USE_CUDA else "cpu",
        "torch_threads": args.threads,
        "torch_version": torch.__version__,
        "opencv_version": cv.__version__,
        "labels": str(args.labels) if args.labels else None,
        "saved_videos": args.save_videos,
        "notes": [
            "Person metrics exclude sports balls; ball counts are reported separately.",
            "detected_frame_ratio is NOT recall; it only counts frames containing a detection.",
            "Adjacent IoU ID consistency and track gaps are unlabeled continuity proxies, "
            "not ground-truth ID switches.",
            "Precision/recall need labeled boxes; "
            "ID-switch counts also need persistent ground-truth IDs.",
            "Ground-truth matching uses greedy one-to-one IoU >= 0.5, not the COCO/MOT protocols.",
            "Processing FPS includes decoding, resize, inference, coordinate conversion "
            "and tracking, but excludes drawing/CSV/encoding.",
            "End-to-end FPS includes metrics, CSV and optional video encoding. "
            "Model warm-up is excluded from both.",
            "No automatically proven optimal setting is selected without labels/manual review.",
        ],
        "results": results,
    }
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved comparison: {args.output}", flush=True)


if __name__ == "__main__":
    main()
