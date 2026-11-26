"""Compare legacy ByteTrack with conservative spatial tracking without overwriting old runs."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import cv2 as cv
import numpy as np
from pitch_homography import PROJECT_ROOT, analysis_frame_count, video_metadata
from roi_analysis import (
    DETECTION_COLUMNS,
    PERSON_CLASS_ID,
    PersonTracker,
    RunMetrics,
    class_aware_nms,
    detection_row,
    draw_detections,
    infer_region_components,
    object_inside,
    validate_settings,
)
from spatial_tracking import (
    TRACK_COLUMNS,
    SpatialTracker,
    draw_spatial_tracks,
    exit_observation_regions,
    load_settings,
    validate_exit_boundaries,
)

COLORS = {"football": (0, 255, 0), "track": (0, 165, 255), "basketball": (255, 120, 0)}


def read_detections(path, metadata):
    frames = defaultdict(list)
    last = -1
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"frame", "confidence", "x1", "y1", "x2", "y2"}
        if not required.issubset(reader.fieldnames or []) or "is_prediction" in reader.fieldnames:
            raise ValueError("Replay needs original detection CSV, never enhanced/prediction rows")
        for row in reader:
            frame = int(row["frame"])
            box = [float(row[name]) for name in ("x1", "y1", "x2", "y2")]
            confidence = float(row["confidence"])
            if (
                not 0 <= frame < metadata["frames"]
                or not np.isfinite(box).all()
                or box[2] <= box[0]
                or box[3] <= box[1]
                or not 0 <= confidence <= 1
            ):
                raise ValueError("Invalid detection frame, box, or confidence")
            if row.get("time_sec") and abs(float(row["time_sec"]) - frame / metadata["fps"]) > 0.01:
                raise ValueError("CSV timestamps do not match source video FPS")
            class_id = int(row.get("class_id") or 0)
            frames[frame].append(
                {
                    "bbox": box,
                    "conf": confidence,
                    "region": row.get("region") or "football",
                    "class_id": class_id,
                    "track_id": None,
                }
            )
            last = max(last, frame)
    return frames, last


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_report(path, summary):
    baseline, enhanced = summary["baseline_metrics"], summary["enhanced_observation_metrics"]
    baseline_ratio, enhanced_ratio = (
        baseline["tracked_detection_ratio"],
        enhanced["tracked_detection_ratio"],
    )
    text = f"""# 공간 정보를 이용한 ROI 추적 비교

실행 상태: {summary["status"]}. 분석 프레임: {summary["frames"]}, FPS: {summary["video"]["fps"]}.
입력 방식: {summary["mode"]}. 실제 출입 경계: {summary["physical_exit_gates"]}개.

| 항목 | 기존 ByteTrack | 보완 추적 |
|---|---:|---:|
| 실제 관측 중 보고 신뢰도 이상 검출 | {baseline["detections"]} | {enhanced["detections"]} |
| 실제 관측에 ID가 붙은 비율 | {baseline_ratio} | {enhanced_ratio} |
| 실제 관측에서 사용된 ID 수 | {baseline["unique_track_ids"]} | {enhanced["unique_track_ids"]} |

예측 표시 관측 수(프레임 합계): {summary["predicted_rows"]}. 위 검출 통계에는 포함하지 않았습니다.
상태별 행 수(인원 수가 아닌 프레임 관측 합계): {summary["state_rows"]}.
이벤트: {summary["events"]}.

## 저장 파일

- `raw_candidates.csv`: 모델 후보. 낮은 신뢰도와 8px ROI 여유를 포함하며 예측은 없습니다.
- `baseline_detections.csv`: 0.15/엄격한 발 ROI + 기존 통합 ByteTrack 비교 결과.
- `enhanced_tracks.csv`: 상태, 공개 ID와 ByteTrack ID, 실제/예측, 마지막 관측 후 시간,
  마지막 실제 발 위치, 속도·방향, 소속 구역, 연결 후보 ID 및 표시 여부.
- `frame_counts.csv`: 현재 관측, 미관측 유지, 예측 표시, ID 불확실 관측의 개별 집계.
- `track_events.csv`: 신규 등록, 재연결, 구역 변경, 출입 확인, 미관측 만료.
- `comparison.mp4`: 왼쪽 기존/오른쪽 보완. `enhanced.mp4`는 보완 원본 해상도 영상.
- `settings.json`, `regions.json`, `exit_boundaries.json`: 이 실행의 재현용 설정 스냅샷.

## 변경 이유

기존 0.15 선제 필터는 ByteTrack의 0.10~0.15 후보를 제거했습니다. 보완 실행은 0.08부터
후보를 전달하고 인원 검출 통계는 별도의 reported_conf(기본 0.15)로 집계합니다.
8px ROI 여유로 경계의 발 흔들림 후보를 남기며, 8px 공간 여유와 3회 연속 관측으로 소속 변경을
확인합니다. 실제 출입은 별도로 지정한 방향성 선을 실제 관측으로 넘어선 경우만 확인합니다.
예측 표시(0.5초), 재연결 대기(2초), 미관측 유지(내부 4초/트랙 2초)는 서로 다른 설정입니다.
기간 내에도 시간·이동·방향·크기 조건이 모호하면 ID를 비워 두고 억지로 붙이지 않습니다.

## 한계

이 표는 정답 인원·정답 ID가 없는 연속성 참고 통계입니다. ID가 적거나 화면이 덜 깜빡인다고
정확도가 입증되는 것은 아닙니다. precision/recall 및 실제 ID switch는 정답 없이 계산하지 않습니다.
예측은 화면 보완이며 실제 관측이나 퇴장 증거가 아닙니다. 장기 가림·밀집 교차·비슷한 박스에서
ID 보존은 보장되지 않습니다. 모호한 관측은 `uncertain`, 확인 안 된 장기 누락도 만료 시
`uncertain`으로 기록하고 폐기합니다. 운동장 ROI 경계는 실제 퇴장선으로 쓰지 않습니다.

출입 경계가 0개면 `exit_confirmed` 기능은 의도적으로 비활성화됩니다. 실제 경계는
`select_exit_boundaries.py`에서 원본 위에 지정해야 합니다. 프레임 밖의 보이지 않는 통과는
관측으로 확인할 수 없으므로 자동 퇴장으로 추정하지 않습니다. 재생 입력이 기존 CSV이면
이미 제거된 낮은 신뢰도/ROI 밖 후보는 복구할 수 없으며, 이를 확인하려면 모델 추론으로 실행하세요.
비교 기준도 공유 후보에 엄격 필터를 적용한 재생입니다.
기존 파일과 비트 단위로 같다는 뜻은 아닙니다.
"""
    Path(path).write_text(text, encoding="utf-8")


def run(args):
    settings = load_settings(args.config)
    metadata = video_metadata(args.video)
    regions = json.loads(args.regions.read_text(encoding="utf-8"))
    polygons = {
        name: [np.asarray(p, np.int32) for p in values if len(p) >= 3]
        for name, values in regions.items()
    }
    if not any(polygons.values()):
        raise ValueError("At least one ground ROI polygon is required")
    exit_data = {
        "version": 1,
        "coordinate_system": "original_video_pixels",
        "video": metadata,
        "gates": [],
    }
    exit_path = args.exits or PROJECT_ROOT / "exit_boundaries.json"
    if args.exits and not exit_path.is_file():
        raise FileNotFoundError(f"Exit-boundary JSON does not exist: {exit_path}")
    if exit_path.exists():
        exit_data = json.loads(exit_path.read_text(encoding="utf-8"))
    gates = validate_exit_boundaries(exit_data, metadata)
    inference_polygons = {
        **polygons,
        **exit_observation_regions(
            gates,
            metadata["size"],
            settings["exit_observation_band_px"],
            settings["exit_endpoint_tolerance_px"],
        ),
    }
    replay = None
    frame_limit = metadata["frames"]
    if args.detections_csv:
        replay, last = read_detections(args.detections_csv, metadata)
        adjacent = args.detections_csv.with_name("summary.json")
        saved = json.loads(adjacent.read_text(encoding="utf-8")) if adjacent.exists() else {}
        if (
            saved.get("video", {}).get("sha256") == metadata["sha256"]
            and isinstance(saved.get("frames"), int)
            and last < saved["frames"] <= metadata["frames"]
        ):
            frame_limit = saved["frames"]
        else:
            frame_limit = analysis_frame_count(args.detections_csv, metadata, last)
    elif not args.weights.is_file():
        raise FileNotFoundError(f"Use existing local model weights: {args.weights}")
    if args.max_frames is not None:
        if args.max_frames < 1:
            raise ValueError("--max-frames must be positive")
        frame_limit = min(frame_limit, args.max_frames)
    stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S")
    destination = (
        args.output_dir or PROJECT_ROOT / "outputs/roi_tracking_runs" / f"{stamp}_{uuid4().hex[:6]}"
    )
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in [
        ("settings.json", settings),
        ("regions.json", regions),
        ("exit_boundaries.json", exit_data),
    ]:
        (destination / name).write_text(json.dumps(data, indent=2), encoding="utf-8")
    legacy = [
        PROJECT_ROOT / "combined_detection.mp4",
        PROJECT_ROOT / "outputs/roi_analysis/detections.csv",
        PROJECT_ROOT / "outputs/roi_analysis/summary.json",
    ]
    original_hashes = {
        str(path.relative_to(PROJECT_ROOT)): file_hash(path) for path in legacy if path.exists()
    }
    model = None
    if replay is None:
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(args.threads)
        model = YOLO(str(args.weights))
    baseline_tracker = PersonTracker(metadata["fps"])
    enhanced_tracker = SpatialTracker(metadata["fps"], regions, settings, gates)
    baseline_metrics, enhanced_metrics = RunMetrics(), RunMetrics()
    states, events = Counter(), Counter()
    frames = predicted = low_candidates = 0
    status = "running"
    started = time.perf_counter()
    w, h = metadata["size"]
    fps = metadata["fps"]
    last_annotated = None
    summary = {}
    print(f"Output (new run, originals preserved): {destination}", flush=True)
    mode = "replay" if replay is not None else "inference"
    print(f"Physical exit gates: {len(gates)}; mode: {mode}", flush=True)
    try:
        with ExitStack() as stack:
            cap = cv.VideoCapture(str(args.video))
            stack.callback(cap.release)
            if not cap.isOpened():
                raise ValueError("Cannot open source video")
            writers = {}
            for name, columns in [
                ("raw_candidates", DETECTION_COLUMNS),
                ("baseline_detections", DETECTION_COLUMNS),
                ("enhanced_tracks", TRACK_COLUMNS),
                (
                    "frame_counts",
                    [
                        "frame",
                        "time_sec",
                        "observed",
                        "weak_observations",
                        "missing_retained",
                        "predicted_displayed",
                        "uncertain_observations",
                    ],
                ),
                ("track_events", ["frame", "track_id", "event", "detail"]),
            ]:
                stream = stack.enter_context(
                    (destination / f"{name}.csv").open("w", newline="", encoding="utf-8-sig")
                )
                writer = (
                    csv.writer(stream)
                    if columns == DETECTION_COLUMNS
                    else csv.DictWriter(stream, fieldnames=columns)
                )
                writer.writerow(columns) if columns == DETECTION_COLUMNS else writer.writeheader()
                writers[name] = writer
            videos = {}
            if not args.no_video:
                for name, size in [
                    ("baseline", (w, h)),
                    ("enhanced", (w, h)),
                    ("comparison", (1920, 540)),
                ]:
                    writer = cv.VideoWriter(
                        str(destination / f"{name}.mp4"), cv.VideoWriter_fourcc(*"mp4v"), fps, size
                    )
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise RuntimeError(f"Cannot create {name} video")
                    videos[name] = writer
            for frame in range(frame_limit):
                ok, source = cap.read()
                if not ok:
                    raise ValueError(f"Source video ended unexpectedly at frame {frame}")
                frame_start = time.perf_counter()
                inference = 0.0
                candidates = []
                if replay is not None:
                    candidates = [dict(item) for item in replay.get(frame, [])]
                else:
                    for name, parts in inference_polygons.items():
                        if not parts:
                            continue
                        x, y, rw, rh = cv.boundingRect(np.concatenate(parts))
                        x0, y0 = max(0, x), max(0, y)
                        x1, y1 = min(w, x + rw), min(h, y + rh)
                        if x1 <= x0 or y1 <= y0:
                            raise ValueError(f"ROI {name} lies outside the original frame")
                        scale = settings["region_scale"].get(name, 2.0)
                        imgsz = settings["region_imgsz"].get(name, 960)
                        validate_settings(scale, imgsz)
                        items, _, timing = infer_region_components(
                            model,
                            source[y0:y1, x0:x1],
                            name,
                            (x0, y0, parts),
                            (w, h),
                            scale,
                            imgsz,
                            settings["candidate_conf"],
                            "cpu",
                            settings["ball_conf"],
                            original_frame=source,
                            context_pixels=settings["context_pixels"],
                            person_margin=settings["roi_margin_px"],
                        )
                        candidates.extend(items)
                        inference += timing["inference_seconds"]
                for item in candidates:
                    region = item["region"]
                    writers["raw_candidates"].writerow(
                        detection_row(
                            frame,
                            fps,
                            item,
                            settings["region_scale"].get(region, 2),
                            settings["region_imgsz"].get(region, 960),
                        )
                    )
                baseline_input = [
                    dict(item)
                    for item in candidates
                    if object_inside(
                        item["bbox"], polygons.get(item["region"], []), item["class_id"]
                    )
                ]
                baseline = class_aware_nms(baseline_input, 0.15, 0.5, 0.25)
                baseline_tracker.update(baseline, (h, w), source)
                enhanced_input = class_aware_nms(
                    candidates,
                    settings["candidate_conf"],
                    settings["nms_iou"],
                    settings["ball_conf"],
                )
                rows = enhanced_tracker.update(frame, enhanced_input, (h, w), source)
                states.update(row["state"] for row in rows)
                predicted += sum(row["is_prediction"] for row in rows)
                low_candidates += sum(
                    item.get("class_id", 0) == 0 and item["conf"] < settings["reported_conf"]
                    for item in enhanced_input
                )
                for item in baseline:
                    name = item["region"]
                    writers["baseline_detections"].writerow(
                        detection_row(
                            frame,
                            fps,
                            item,
                            settings["region_scale"].get(name, 2),
                            settings["region_imgsz"].get(name, 960),
                        )
                    )
                writers["enhanced_tracks"].writerows(rows)
                writers["frame_counts"].writerow(
                    {"frame": frame, "time_sec": frame / fps, **enhanced_tracker.counts}
                )
                for event in enhanced_tracker.events:
                    events[event["event"]] += 1
                    writers["track_events"].writerow(event)
                enhanced_tracker.events.clear()
                actual = [
                    {
                        "bbox": [row[key] for key in ("x1", "y1", "x2", "y2")],
                        "track_id": row["track_id"],
                        "conf": row["confidence"],
                    }
                    for row in rows
                    if row["is_observed"] and row["reportable_detection"]
                ]
                processing = time.perf_counter() - frame_start
                baseline_metrics.add(
                    frame,
                    [item for item in baseline if item["class_id"] == PERSON_CLASS_ID],
                    processing,
                    inference,
                )
                enhanced_metrics.add(frame, actual, processing, inference)
                if videos or args.preview or frame == frame_limit - 1:
                    left = draw_detections(source, baseline, COLORS)
                    cv.rectangle(left, (0, 0), (w, 38), (20, 20, 20), -1)
                    cv.putText(
                        left,
                        f"BASELINE actual detections | Frame {frame}",
                        (12, 26),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        1,
                    )
                    right = draw_spatial_tracks(source, rows, enhanced_tracker.counts, gates)
                    comparison = np.hstack(
                        [cv.resize(left, (960, 540)), cv.resize(right, (960, 540))]
                    )
                    if videos:
                        videos["baseline"].write(left)
                        videos["enhanced"].write(right)
                        videos["comparison"].write(comparison)
                    last_annotated = right
                    if args.preview:
                        cv.imshow("Baseline | Spatial tracking (Esc stops)", comparison)
                frames += 1
                if frame % 30 == 0:
                    print(f"Frame {frame}: {enhanced_tracker.counts}", flush=True)
                if args.preview and cv.waitKey(1) & 0xFF == 27:
                    status = "stopped_by_user"
                    break
            else:
                status = "completed"
    except BaseException:
        status = "failed_or_interrupted"
        raise
    finally:
        summary = {
            "status": status,
            "frames": frames,
            "video": metadata,
            "mode": "replay" if replay is not None else "inference",
            "source_csv": str(args.detections_csv) if args.detections_csv else None,
            "physical_exit_gates": len(gates),
            "predicted_rows": predicted,
            "low_confidence_candidates": low_candidates,
            "state_rows": dict(states),
            "events": dict(events),
            "elapsed_seconds": time.perf_counter() - started,
            "baseline_metrics": baseline_metrics.summary(),
            "enhanced_observation_metrics": enhanced_metrics.summary(),
            "original_hashes": original_hashes,
            "originals_unchanged": all(
                file_hash(PROJECT_ROOT / name) == digest for name, digest in original_hashes.items()
            ),
        }
        (destination / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_report(destination / "REPORT.md", summary)
        if last_annotated is not None:
            cv.imencode(".png", last_annotated)[1].tofile(str(destination / "last_frame.png"))
        if args.preview:
            cv.destroyAllWindows()
    print(f"Saved comparison: {destination}", flush=True)
    return destination, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=PROJECT_ROOT /"data"/ "test2.mp4")
    parser.add_argument("--regions", type=Path, default=PROJECT_ROOT / "roi_config.json")
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--exits",
        type=Path,
        help="Saved physical exit gates; default exit_boundaries.json if present",
    )
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "yolo11n.pt")
    parser.add_argument(
        "--detections-csv", type=Path, help="Replay original detections; no model inference"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Must not exist; default is a new timestamped directory"
    )
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--no-video", action="store_true", help="Save CSV/metrics only")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    return run(args)


if __name__ == "__main__":
    main()
