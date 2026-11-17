"""Detect people in pre-exported polygon ROI videos and merge detections into original video.

Expected files (from roi_selector.py):
  playground.mp4, roi_config.json,
  roi_output/football.mp4, roi_output/track.mp4, roi_output/basketball.mp4

Usage:
  pip install ultralytics opencv-python numpy torch
  python roi_yolo_merge.py
"""
from pathlib import Path
import json

import cv2 as cv
import numpy as np
from ultralytics import YOLO

# ---------- USER SETTINGS ----------
# 이 파이썬 파일 위치를 기준으로 프로젝트 루트 계산
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_VIDEO = PROJECT_ROOT / "data" / "test2.mp4"
CONFIG_FILE = PROJECT_ROOT / "roi_output" / "roi_config.json"
ROI_FOLDER = PROJECT_ROOT / "roi_output"
OUTPUT_VIDEO = PROJECT_ROOT / "combined_detection.mp4"
MODEL_WEIGHTS = "yolo11n.pt"   # Or your trained best.pt
IMGSZ = 960
CONF = 0.15
IOU_NMS = 0.50
SCALE = 2.0                 # Enlargement on detection input ONLY (see notes below)
USE_CUDA = True              # RTX 3050; set False for CPU
SHOW_PREVIEW = True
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


def nms_detections(detections, confidence_threshold=CONF, iou_threshold=IOU_NMS):
    if not detections:
        return []
    boxes_xywh = []
    scores = []
    for item in detections:
        x1, y1, x2, y2 = item["bbox"]
        boxes_xywh.append([int(x1), int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1))])
        scores.append(float(item["conf"]))
    indices = cv.dnn.NMSBoxes(boxes_xywh, scores, confidence_threshold, iou_threshold)
    if indices is None or len(indices) == 0:
        return []
    return [detections[int(i)] for i in np.asarray(indices).reshape(-1)]


def main():
    for path in (ORIGINAL_VIDEO, CONFIG_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")
    if not ROI_FOLDER.is_dir():
        raise FileNotFoundError(f"ROI folder not found: {ROI_FOLDER}")
    if SCALE <= 0:
        raise ValueError("SCALE must be > 0")

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)

    model = YOLO(MODEL_WEIGHTS)
    original_cap = cv.VideoCapture(str(ORIGINAL_VIDEO))
    if not original_cap.isOpened():
        raise RuntimeError(f"Could not open {ORIGINAL_VIDEO}")

    roi_caps = {}
    roi_origins = {}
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
            print(f"[ROI] {name}: offset=({crop_x},{crop_y}), file={roi_path}")

        if not roi_caps:
            raise RuntimeError("No valid ROI video was found")

        writer = cv.VideoWriter(
            str(OUTPUT_VIDEO), cv.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create output: {OUTPUT_VIDEO}")
        try:
            device = 0 if USE_CUDA else "cpu"
            frame_idx = 0
            while True:
                ok, original_frame = original_cap.read()
                if not ok:
                    break

                all_detections = []
                # Read EXACTLY one frame from each ROI for each original frame.
                for name, cap in roi_caps.items():
                    ok_roi, roi_frame = cap.read()
                    if not ok_roi:
                        raise RuntimeError(
                            f"ROI video '{name}' ended at original frame {frame_idx}. "
                            "All videos must come from the same original and preserve every frame."
                        )
                    # Saved ROIs already have black pixels outside their polygon.
                    h_roi, w_roi = roi_frame.shape[:2]
                    target_width = max(1, int(round(w_roi * SCALE)))
                    target_height = max(1, int(round(h_roi * SCALE)))
                    enlarged = cv.resize(roi_frame, (target_width, target_height),
                                         interpolation=cv.INTER_LINEAR)
                    sx = target_width / w_roi
                    sy = target_height / h_roi
                    # Ultralytics preprocesses to imgsz again. Enlarging can have
                    # little/no benefit for ROIs already larger than imgsz.
                    pred = model.predict(
                        source=enlarged, imgsz=IMGSZ, conf=CONF,
                        classes=[0], device=device, half=USE_CUDA,
                        verbose=False,
                    )[0]
                    if pred.boxes is None or len(pred.boxes) == 0:
                        continue
                    crop_x, crop_y, polygons = roi_origins[name]
                    for box in pred.boxes:
                        ax1, ay1, ax2, ay2 = map(float, box.xyxy[0].cpu().numpy())
                        # Invert enlargement then add saved ROI crop origin.
                        x1 = ax1 / sx + crop_x
                        y1 = ay1 / sy + crop_y
                        x2 = ax2 / sx + crop_x
                        y2 = ay2 / sy + crop_y
                        x1, x2 = np.clip([x1, x2], 0, width - 1)
                        y1, y2 = np.clip([y1, y2], 0, height - 1)
                        if x2 <= x1 or y2 <= y1:
                            continue

                        # Only retain detections whose foot point lies inside the
                        # chosen polygon for that ROI (in ORIGINAL image pixels).
                        foot_x = float((x1 + x2) / 2)
                        foot_y = float(y2)
                        in_region = any(
                            cv.pointPolygonTest(p, (foot_x, foot_y), False) >= 0
                            for p in polygons
                        )
                        if not in_region:
                            continue
                        all_detections.append({
                            "bbox": [float(x1), float(y1), float(x2), float(y2)],
                            "conf": float(box.conf[0]), "region": name,
                        })

                merged = nms_detections(all_detections)
                annotated = original_frame.copy()
                for item in merged:
                    x1, y1, x2, y2 = (int(round(v)) for v in item["bbox"])
                    region = item["region"]
                    color = REGION_COLORS.get(region, (0, 255, 255))
                    cv.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv.circle(annotated, ((x1 + x2) // 2, y2), 4, (0, 0, 255), -1)
                    cv.putText(annotated, f'{region} {item["conf"]:.2f}',
                               (x1, max(15, y1 - 5)), cv.FONT_HERSHEY_SIMPLEX,
                               0.46, color, 1)

                cv.putText(annotated, f'Frame {frame_idx}  People {len(merged)}',
                           (18, 35), cv.FONT_HERSHEY_SIMPLEX, 0.9,
                           (255, 255, 255), 2)
                writer.write(annotated)
                frame_idx += 1
                print(f'\rFrame {frame_idx}: {len(merged)} people', end='', flush=True)
                if SHOW_PREVIEW:
                    preview_scale = min(1.0, MAX_PREVIEW_WIDTH / width)
                    preview = cv.resize(annotated, None, fx=preview_scale, fy=preview_scale)
                    cv.imshow("Merged detection (ESC to stop)", preview)
                    if cv.waitKey(1) & 0xFF == 27:
                        break
            print(f'\nSaved: {OUTPUT_VIDEO}')
        finally:
            writer.release()
    finally:
        original_cap.release()
        for cap in roi_caps.values():
            cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
