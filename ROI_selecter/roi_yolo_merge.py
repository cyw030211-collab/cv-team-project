"""Detect and track in original coordinates; default output is a NEW comparison run.

Use --legacy only to explicitly run the original pipeline and its original output paths.

Expected files (from roi_selector.py):
  test2.mp4, roi_config.json,
  roi_output/football.mp4, roi_output/track.mp4, roi_output/basketball.mp4

Usage:
  pip install ultralytics opencv-python numpy torch
  python ROI_selecter/roi_yolo_merge.py
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from roi_analysis import (
    BALL_CLASS_ID,
    DETECTION_COLUMNS,
    PERSON_CLASS_ID,
    PersonTracker,
    RunMetrics,
    class_aware_nms,
    detection_row,
    draw_detections,
    infer_region_components,
    validate_settings,
)
from ultralytics import YOLO

# ---------- USER SETTINGS ----------
# 이 파이썬 파일 위치를 기준으로 프로젝트 루트 계산
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_VIDEO = PROJECT_ROOT /"data"/ "test2.mp4"
CONFIG_FILE = PROJECT_ROOT / "roi_config.json"
ROI_FOLDER = PROJECT_ROOT / "roi_output"
OUTPUT_VIDEO = PROJECT_ROOT / "combined_detection.mp4"
MODEL_WEIGHTS = "yolo11n.pt"  # Or your trained best.pt
# YOLO가 실제 분석할 이미지의 긴 변 길이 (32의 배수).
# 새 구역에 별도 설정이 없으면 IMGSZ를 기본값으로 사용합니다.
IMGSZ = 960
REGION_IMGSZ = {
    "football": 2560,  # 멀리 있는 작은 사람을 더 큰 입력 해상도로 분석
    "track": 1536,
    "basketball": 960,
}
CONF = 0.15
BALL_CONF = 0.25  # 공 검출 신뢰도. None으로 설정하면 공 검출을 끕니다.
IOU_NMS = 0.50
SCALE = 2.0  # Default OpenCV zoom for regions without an override
REGION_SCALE = {  # OpenCV 확대 배율: YOLO의 REGION_IMGSZ와 독립적인 설정
    "football": 2.0,
    "track": 2.0,
    "basketball": 2.0,
}
USE_CUDA = False  # Set True to use a CUDA-enabled GPU
ENABLE_TRACKING = True
SHOW_PREVIEW = True
SHOW_REGION_PREVIEW = True
SAVE_REGION_VIDEOS = True
ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "roi_analysis"
MAX_PREVIEW_WIDTH = 1280
REGION_COLORS = {
    "football": (0, 255, 0),
    "track": (0, 165, 255),
    "basketball": (255, 120, 0),
}


def get_saved_crop_origin(polygons):
    """Replicate cv.boundingRect crop calculation in the earlier roi_selector.py."""
    valid = [np.asarray(p, dtype=np.int32) for p in polygons if len(p) >= 3]
    if not valid:
        return None
    points = np.concatenate(valid, axis=0)
    x, y, w, h = cv.boundingRect(points)
    return max(0, x), max(0, y), valid


def nms_detections(
    detections, confidence_threshold=CONF, iou_threshold=IOU_NMS, ball_confidence=None
):
    return class_aware_nms(detections, confidence_threshold, iou_threshold, ball_confidence)


def main(max_frames=None):
    for path in (ORIGINAL_VIDEO, CONFIG_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")
    if not ROI_FOLDER.is_dir():
        raise FileNotFoundError(f"ROI folder not found: {ROI_FOLDER}")
    validate_settings(SCALE, IMGSZ)

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)

    model = YOLO(MODEL_WEIGHTS)
    original_cap = cv.VideoCapture(str(ORIGINAL_VIDEO))
    if not original_cap.isOpened():
        raise RuntimeError(f"Could not open {ORIGINAL_VIDEO}")

    roi_caps = {}
    roi_origins = {}
    roi_imgsz = {}
    roi_scales = {}
    region_writers = {}
    csv_file = None
    preview_windows = set()
    try:
        fps = original_cap.get(cv.CAP_PROP_FPS) or 30.0
        width = int(original_cap.get(cv.CAP_PROP_FRAME_WIDTH))
        height = int(original_cap.get(cv.CAP_PROP_FRAME_HEIGHT))

        for name, polygons in config.items():
            if not polygons:
                continue
            meta = get_saved_crop_origin(polygons)
            if meta is None:
                continue
            crop_x, crop_y, valid_polygons = meta
            region_imgsz = REGION_IMGSZ.get(name, IMGSZ)
            region_scale = REGION_SCALE.get(name, SCALE)
            validate_settings(region_scale, region_imgsz)
            roi_path = ROI_FOLDER / f"{name}.mp4"
            if not roi_path.exists():
                print(f"[SKIP] ROI video missing: {roi_path}")
                continue
            cap = cv.VideoCapture(str(roi_path))
            if not cap.isOpened():
                print(f"[SKIP] Could not open: {roi_path}")
                continue
            roi_fps = cap.get(cv.CAP_PROP_FPS)
            if roi_fps and abs(roi_fps - fps) > 0.01:
                raise ValueError(f"FPS mismatch: {name}={roi_fps}, original={fps}")
            roi_caps[name] = cap
            roi_origins[name] = (crop_x, crop_y, valid_polygons)
            roi_imgsz[name] = region_imgsz
            roi_scales[name] = region_scale
            roi_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
            roi_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
            print(
                f"[ROI] {name}: crop={roi_width}x{roi_height}, "
                f"scale={region_scale}, imgsz={region_imgsz}, "
                f"offset=({crop_x},{crop_y}), file={roi_path}"
            )

        if not roi_caps:
            raise RuntimeError("No valid ROI video was found")

        writer = cv.VideoWriter(
            str(OUTPUT_VIDEO), cv.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create output: {OUTPUT_VIDEO}")
        try:
            device = 0 if USE_CUDA else "cpu"
            tracker = PersonTracker(fps) if ENABLE_TRACKING else None
            metrics = RunMetrics()
            ball_metrics = RunMetrics()
            ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
            csv_file = (ANALYSIS_DIR / "detections.csv").open("w", newline="", encoding="utf-8-sig")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(DETECTION_COLUMNS)
            frame_idx = 0
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break
                frame_started = time.perf_counter()
                ok, original_frame = original_cap.read()
                if not ok:
                    break

                all_detections = []
                enlarged_regions = {}
                inference_seconds = 0.0
                # Read EXACTLY one frame from each ROI for each original frame.
                for name, cap in roi_caps.items():
                    ok_roi, roi_frame = cap.read()
                    if not ok_roi:
                        raise RuntimeError(
                            f"ROI video '{name}' ended at original frame {frame_idx}. "
                            "All videos must come from the same original and preserve every frame."
                        )
                    items, enlarged, timing = infer_region_components(
                        model,
                        roi_frame,
                        name,
                        roi_origins[name],
                        (width, height),
                        roi_scales[name],
                        roi_imgsz[name],
                        CONF,
                        device,
                        ball_confidence=BALL_CONF,
                        original_frame=original_frame,
                    )
                    all_detections.extend(items)
                    inference_seconds += timing["inference_seconds"]
                    enlarged_regions[name] = (enlarged, timing["sx"], timing["sy"])

                merged = nms_detections(all_detections, CONF, IOU_NMS, BALL_CONF)
                if tracker:
                    tracker.update(merged, (height, width), original_frame)
                people = [item for item in merged if item["class_id"] == PERSON_CLASS_ID]
                balls = [item for item in merged if item["class_id"] == BALL_CLASS_ID]
                processing_seconds = time.perf_counter() - frame_started
                metrics.add(frame_idx, people, processing_seconds, inference_seconds)
                ball_metrics.add(frame_idx, balls, processing_seconds, inference_seconds)
                annotated = draw_detections(original_frame, merged, REGION_COLORS)
                for item in merged:
                    name = item["region"]
                    csv_writer.writerow(
                        detection_row(frame_idx, fps, item, roi_scales[name], roi_imgsz[name])
                    )
                csv_file.flush()

                for name, (enlarged, sx, sy) in enlarged_regions.items():
                    crop_x, crop_y, _ = roi_origins[name]
                    items = [item for item in merged if item["region"] == name]
                    region_frame = draw_detections(
                        enlarged, items, REGION_COLORS, offset=(crop_x, crop_y), scale=(sx, sy)
                    )
                    # Pad only the right/bottom edge if MP4 needs an even image size.
                    rh, rw = region_frame.shape[:2]
                    if SAVE_REGION_VIDEOS:
                        if name not in region_writers:
                            region_writers[name] = cv.VideoWriter(
                                str(ANALYSIS_DIR / f"{name}_enlarged.mp4"),
                                cv.VideoWriter_fourcc(*"mp4v"),
                                fps,
                                (rw + rw % 2, rh + rh % 2),
                            )
                            if not region_writers[name].isOpened():
                                raise RuntimeError(f"Could not create enlarged video for {name}")
                        region_writers[name].write(
                            cv.copyMakeBorder(
                                region_frame, 0, rh % 2, 0, rw % 2, cv.BORDER_CONSTANT, value=0
                            )
                        )
                    if SHOW_REGION_PREVIEW:
                        title = f"ROI {name} | OpenCV x{roi_scales[name]} | YOLO {roi_imgsz[name]}"
                        if title not in preview_windows:
                            cv.namedWindow(title, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
                            factor = min(1.0, 960 / rw, 600 / rh)
                            cv.resizeWindow(
                                title, max(1, round(rw * factor)), max(1, round(rh * factor))
                            )
                            preview_windows.add(title)
                        cv.imshow(title, region_frame)

                cv.putText(
                    annotated,
                    f"Frame {frame_idx}  People {len(people)}  Balls {len(balls)}",
                    (18, 35),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                )
                writer.write(annotated)
                frame_idx += 1
                print(
                    f"\rFrame {frame_idx}: {len(people)} people, {len(balls)} balls",
                    end="",
                    flush=True,
                )
                if SHOW_PREVIEW:
                    preview_scale = min(1.0, MAX_PREVIEW_WIDTH / width)
                    preview = cv.resize(annotated, None, fx=preview_scale, fy=preview_scale)
                    cv.imshow("Merged detection (ESC to stop)", preview)
                if (SHOW_PREVIEW or SHOW_REGION_PREVIEW) and cv.waitKey(1) & 0xFF == 27:
                    break
            summary = {
                "coordinate_system": "original_video_pixels",
                "source_fps": fps,
                "original_size": [width, height],
                "opencv_scales": roi_scales,
                "region_imgsz": roi_imgsz,
                "confidence": CONF,
                "ball_confidence": BALL_CONF,
                "tracking": ENABLE_TRACKING,
                "inference_source": "original_frame_per_polygon_with_48px_context",
                "metrics": metrics.summary(),
                "ball_metrics": ball_metrics.summary(),
            }
            (ANALYSIS_DIR / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            print(f"\nSaved: {OUTPUT_VIDEO}")
            print(f"Enlarged videos, original-coordinate CSV, and metrics: {ANALYSIS_DIR}")
        finally:
            writer.release()
    finally:
        if csv_file:
            csv_file.close()
        for region_writer in region_writers.values():
            region_writer.release()
        original_cap.release()
        for cap in roi_caps.values():
            cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-preview", action="store_true", help="Save results without opening windows"
    )
    parser.add_argument("--max-frames", type=int, help="Process only this many consecutive frames")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--enhanced",
        action="store_true",
        help="Spatial tracking in a NEW run folder (default; flag kept for compatibility)",
    )
    mode.add_argument(
        "--legacy",
        action="store_true",
        help="Explicitly use original pipeline/output paths (may overwrite those outputs)",
    )
    parser.add_argument("--tracking-config", type=Path)
    parser.add_argument("--exit-boundaries", type=Path)
    parser.add_argument(
        "--run-dir", type=Path, help="Enhanced run directory; must not already exist"
    )
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if not args.legacy:
        from roi_tracking import main as enhanced_main

        enhanced_args = []
        for option, value in [
            ("--config", args.tracking_config),
            ("--exits", args.exit_boundaries),
            ("--output-dir", args.run_dir),
            ("--max-frames", args.max_frames),
        ]:
            if value is not None:
                enhanced_args.extend([option, str(value)])
        if not args.no_preview:
            enhanced_args.append("--preview")
        enhanced_main(enhanced_args)
        raise SystemExit(0)
    if args.tracking_config or args.exit_boundaries or args.run_dir:
        parser.error("--tracking-config, --exit-boundaries, --run-dir cannot be used with --legacy")
    if args.no_preview:
        SHOW_PREVIEW = SHOW_REGION_PREVIEW = False
    main(max_frames=args.max_frames)
