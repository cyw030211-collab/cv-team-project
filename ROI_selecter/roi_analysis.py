"""Shared ROI inference, original-coordinate tracking, and comparison metrics."""

import math
import time
from collections import defaultdict
from types import SimpleNamespace

import cv2 as cv
import numpy as np


def validate_settings(scale, imgsz):
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("OpenCV scale must be a finite positive number")
    if not isinstance(imgsz, int) or imgsz < 32 or imgsz % 32:
        raise ValueError("YOLO imgsz must be a positive multiple of 32")


def foot_inside(box, polygons):
    x1, _, x2, y2 = box
    return any(
        cv.pointPolygonTest(p, (float((x1 + x2) / 2), float(y2)), False) >= 0 for p in polygons
    )


def infer_region(model, frame, name, origin, original_size, scale, imgsz, confidence, device):
    """YOLO returns source-image coordinates; undo OpenCV resize, then add crop origin."""
    validate_settings(scale, imgsz)
    started = time.perf_counter()
    height, width = frame.shape[:2]
    target = (max(1, round(width * scale)), max(1, round(height * scale)))
    enlarged = cv.resize(frame, target, interpolation=cv.INTER_LINEAR)
    sx, sy = target[0] / width, target[1] / height
    options = {"half": True} if device != "cpu" else {}
    if device != "cpu":
        import torch

        torch.cuda.synchronize(device)
    inference_started = time.perf_counter()
    prediction = model.predict(
        source=enlarged,
        imgsz=imgsz,
        conf=confidence,
        classes=[0],
        device=device,
        verbose=False,
        **options,
    )[0]
    if device != "cpu":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started
    crop_x, crop_y, polygons = origin
    original_width, original_height = original_size
    items = []
    if prediction.boxes is not None:
        boxes = prediction.boxes.xyxy.cpu().numpy()
        scores = prediction.boxes.conf.cpu().numpy()
        for box, score in zip(boxes, scores, strict=True):
            x1, y1, x2, y2 = map(float, box)
            mapped = [
                float(np.clip(x1 / sx + crop_x, 0, original_width - 1)),
                float(np.clip(y1 / sy + crop_y, 0, original_height - 1)),
                float(np.clip(x2 / sx + crop_x, 0, original_width - 1)),
                float(np.clip(y2 / sy + crop_y, 0, original_height - 1)),
            ]
            if mapped[2] > mapped[0] and mapped[3] > mapped[1] and foot_inside(mapped, polygons):
                items.append(
                    {"bbox": mapped, "conf": float(score), "region": name, "track_id": None}
                )
    return (
        items,
        enlarged,
        {
            "sx": sx,
            "sy": sy,
            "inference_seconds": inference_seconds,
            "processing_seconds": time.perf_counter() - started,
        },
    )


class PersonTracker:
    """Attach ByteTrack IDs to detections without replacing their original-coordinate boxes."""

    def __init__(self, fps):
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.tracker = BYTETracker(
            SimpleNamespace(
                track_high_thresh=0.25,
                track_low_thresh=0.10,
                new_track_thresh=0.25,
                track_buffer=max(1, round(fps * 2)),
                match_thresh=0.8,
                fuse_score=True,
            )
        )

    def update(self, items, original_shape, frame=None):
        from ultralytics.engine.results import Boxes

        data = np.array(
            [[*item["bbox"], item["conf"], 0] for item in items], dtype=np.float32
        ).reshape(-1, 6)
        tracks = self.tracker.update(Boxes(data, original_shape).cpu().numpy(), frame)
        for item in items:
            item["track_id"] = None
        for track in tracks:
            index = int(track[-1])
            if 0 <= index < len(items):
                items[index]["track_id"] = int(track[4])
        return items


def box_iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def match_boxes(left, right, threshold=0.5):
    """Greedy, one-to-one IoU matching; this is not the COCO/MOT evaluation protocol."""
    candidates = sorted(
        (
            (box_iou(a["bbox"], b["bbox"]), i, j)
            for i, a in enumerate(left)
            for j, b in enumerate(right)
        ),
        reverse=True,
    )
    used_left, used_right, matches = set(), set(), []
    for iou, i, j in candidates:
        if iou < threshold:
            break
        if i not in used_left and j not in used_right:
            matches.append((i, j))
            used_left.add(i)
            used_right.add(j)
    return matches


class RunMetrics:
    """Unlabeled continuity proxies are kept separate from ground-truth metrics."""

    def __init__(self):
        self.frames = self.detected_frames = self.detections = self.tracked = 0
        self.processing_seconds = self.inference_seconds = 0.0
        self.track_frames = defaultdict(list)
        self.previous = []
        self.adjacent_matches = self.consistent_ids = 0
        self.labeled_frames = self.gt_count = self.tp = self.fp = self.fn = self.id_switches = 0
        self.gt_last_ids = {}
        self.gt_id_pairs = 0

    def add(self, frame_index, items, seconds, inference_seconds, labels=None):
        self.frames += 1
        self.detected_frames += bool(items)
        self.detections += len(items)
        self.processing_seconds += seconds
        self.inference_seconds += inference_seconds
        tracked_items = [item.copy() for item in items if item.get("track_id") is not None]
        self.tracked += len(tracked_items)
        for item in tracked_items:
            self.track_frames[item["track_id"]].append(frame_index)
        for i, j in match_boxes(self.previous, tracked_items, threshold=0.3):
            self.adjacent_matches += 1
            self.consistent_ids += self.previous[i]["track_id"] == tracked_items[j]["track_id"]
        self.previous = tracked_items
        if labels is not None:
            matches = match_boxes(items, labels)
            self.labeled_frames += 1
            self.gt_count += len(labels)
            self.tp += len(matches)
            self.fp += len(items) - len(matches)
            self.fn += len(labels) - len(matches)
            for i, j in matches:
                gt_id, predicted_id = labels[j].get("id"), items[i].get("track_id")
                if gt_id is None or predicted_id is None:
                    continue
                gt_id = str(gt_id)
                previous = self.gt_last_ids.get(gt_id)
                if previous and previous[0] == frame_index - 1:
                    self.gt_id_pairs += 1
                    self.id_switches += previous[1] != predicted_id
                self.gt_last_ids[gt_id] = (frame_index, predicted_id)

    def summary(self):
        lengths = [len(frames) for frames in self.track_frames.values()]
        gaps = sum(
            b > a + 1
            for frames in self.track_frames.values()
            for a, b in zip(frames, frames[1:], strict=False)
        )
        return {
            "frames": self.frames,
            "detections": self.detections,
            "mean_detections_per_frame": self.detections / self.frames if self.frames else 0,
            "detected_frame_ratio": self.detected_frames / self.frames if self.frames else 0,
            "processing_fps": self.frames / self.processing_seconds
            if self.processing_seconds
            else None,
            "inference_fps": self.frames / self.inference_seconds
            if self.inference_seconds
            else None,
            "tracked_detection_ratio": self.tracked / self.detections if self.detections else None,
            "unique_track_ids": len(lengths),
            "mean_track_observations": float(np.mean(lengths)) if lengths else None,
            "track_reappearance_gaps": gaps,
            "adjacent_iou_id_consistency": self.consistent_ids / self.adjacent_matches
            if self.adjacent_matches
            else None,
            "adjacent_iou_matches": self.adjacent_matches,
            "labeled_frames": self.labeled_frames,
            "precision": self.tp / (self.tp + self.fp)
            if self.labeled_frames and self.tp + self.fp
            else None,
            "recall": self.tp / self.gt_count if self.gt_count else None,
            "gt_id_switches_consecutive_frames": self.id_switches if self.gt_id_pairs else None,
            "gt_id_consecutive_pairs": self.gt_id_pairs,
            "tp": self.tp if self.labeled_frames else None,
            "fp": self.fp if self.labeled_frames else None,
            "fn": self.fn if self.labeled_frames else None,
        }


def draw_detections(frame, items, colors, offset=(0, 0), scale=(1.0, 1.0)):
    """Render global boxes either on the original frame or an independently enlarged crop."""
    image = frame.copy()
    for item in items:
        x1, y1, x2, y2 = item["bbox"]
        x1, x2 = round((x1 - offset[0]) * scale[0]), round((x2 - offset[0]) * scale[0])
        y1, y2 = round((y1 - offset[1]) * scale[1]), round((y2 - offset[1]) * scale[1])
        color = colors.get(item["region"], (0, 255, 255))
        cv.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv.circle(image, ((x1 + x2) // 2, y2), 3, (0, 0, 255), -1)
        identity = f" ID {item['track_id']}" if item.get("track_id") is not None else ""
        text = f"{item['region']}{identity} {item['conf']:.2f}"
        cv.putText(
            image, text, (max(0, x1), max(15, y1 - 5)), cv.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
        )
    return image
