"""Read immutable detection/world CSVs; keep original and segmented keys auditable."""

import ast
import bisect
import csv
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .manager import Observation
from .numerics import mapped_covariance


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=()):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FeatureCache:
    def __init__(self, path=None):
        self.values = defaultdict(list)
        if path:
            with np.load(path, allow_pickle=False) as file:
                for key, frame, embedding, hsv in zip(
                    file["keys"], file["frames"], file["embeddings"], file["hsv"], strict=True
                ):
                    self.values[str(key)].append((int(frame), embedding, hsv))
        for values in self.values.values():
            values.sort(key=lambda value: value[0])

    def at(self, key, frame, max_age_frames=15):
        values = self.values[key]
        index = bisect.bisect_right([r[0] for r in values], frame) - 1
        if index >= 0 and frame - values[index][0] <= max_age_frames:
            return values[index][1:]
        return None, None


def load_manifest(path):
    path = Path(path).resolve()
    manifest = read_json(path)

    def resolve(value):
        p = Path(value)
        return p if p.is_absolute() else (path.parent / p).resolve()

    manifest["source"] = resolve(manifest["source"])
    manifest["detections"] = resolve(manifest["detections"])
    for key in ("features", "frame_registration", "sync_proof"):
        if manifest.get(key):
            manifest[key] = resolve(manifest[key])
    return manifest


def load_observations(manifest):
    source = manifest["source"]
    mapping = read_json(source / "map/global_id_mapping.json")
    cal = read_json(source / "map/world_calibration.json")
    clock_override = None
    if manifest.get("sync_proof"):
        proof = read_json(manifest["sync_proof"])
        if not proof.get("verified_by_event"):
            raise ValueError("Common-event clock proof did not pass validation")
        bounds = []
        for camera in ("wide", "zoom"):
            meta = read_json(manifest["detections"] / camera / f"{camera}_metadata.json")
            video = Path(manifest.get("videos", {}).get(camera, meta["source"]))
            if digest(video) != proof["videos"][camera]["sha256"]:
                raise ValueError("Sync proof belongs to another video")
            stats = read_csv(manifest["detections"] / camera / "detection_stats.csv")
            values = np.array([float(r["timestamp"]) for r in stats])
            if camera == "zoom":
                values = values * proof["scale"] + proof["offset_s"]
            bounds.append((float(values.min()), float(values.max())))
        mapping.update(
            start_s=max(x[0] for x in bounds),
            end_s=min(x[1] for x in bounds),
            sync=proof,
            zoom_offset_s=proof["offset_s"],
        )
        manifest["sync"] = dict(
            status="verified",
            sigma_s=proof["sigma_s"],
            allow_bounded_estimate=False,
            proof=str(manifest["sync_proof"]),
        )
        clock_override = proof
    start, end, fps = mapping["start_s"], mapping["end_s"], mapping["fps"]
    count = int(np.floor((end - start) * fps + 1e-8)) + 1
    features = FeatureCache(manifest.get("features"))
    motion = read_json(manifest["frame_registration"]) if manifest.get("frame_registration") else {}
    legacy, batches, audit = [], defaultdict(list), []
    cameras = manifest.get("cameras", list(cal["reference_sizes"]))
    source_hashes = {}
    metadata = {}
    for camera in cameras:
        path = source / f"world_tracks/{camera}_world_tracks.csv"
        source_hashes[str(path)] = digest(path)
        metadata[camera] = read_json(manifest["detections"] / camera / f"{camera}_metadata.json")
        for row in read_csv(path):
            for key in (
                "t",
                "timestamp",
                "sync_timestamp",
                "x",
                "y",
                "confidence",
                "position_uncertainty",
                "roi_distance",
                "foot_x",
                "foot_y",
                "bbox_height",
            ):
                row[key] = float(row[key])
            for key in ("frame_id", "kept"):
                row[key] = int(row[key])
            if clock_override:
                row["t"] = row["timestamp"]
                if camera == "zoom":
                    row["t"] = row["t"] * clock_override["scale"] + clock_override["offset_s"]
                row["sync_timestamp"] = row["t"]
            if not np.isfinite([row["t"], row["x"], row["y"], row["confidence"]]).all():
                raise ValueError(f"Non-finite source observation: {path}:{row['frame_id']}")
            row["box"] = ast.literal_eval(row["box"])
            H = np.asarray(cal[f"H_{camera}_to_world"])
            if camera in motion:
                H = H @ np.asarray(motion[camera][row["frame_id"]])
            pixel_std = min(8.0, max(2.0, row["bbox_height"] * 0.035))
            _, R = mapped_covariance(
                H,
                (row["foot_x"], row["foot_y"]),
                (pixel_std, pixel_std * 1.5),
                manifest.get("calibration_std_m", {}).get(camera, 0.45),
            )
            row["R"] = R * (1 + max(0.0, 0.5 - row["confidence"]))
            embedding, hsv = features.at(
                row["key"],
                row["frame_id"],
                max_age_frames=max(1, round(metadata[camera]["fps"] * 0.5)),
            )
            row["embedding"], row["causal_hsv"] = embedding, hsv
            row["original_key"] = row["key"]
            buffer_m = manifest.get("ownership_buffer_m", 0.5)
            row["display_eligible"] = bool(
                row["kept"]
                and not (
                    (camera == "wide" and row["roi_distance"] > buffer_m)
                    or (camera == "zoom" and row["roi_distance"] < -buffer_m)
                )
            )
            legacy.append(row)
    # Collapse only multiple temporal samples of the very same Local ID in a bin.
    bins = {}
    for row in legacy:
        frame = round((row["t"] - start) * fps)
        if not 0 <= frame < count or not start - 1e-8 <= row["t"] <= end + 1e-8:
            continue
        identity = frame, row["camera"], row["key"]
        previous = bins.get(identity)
        if previous is None or abs(row["t"] - (start + frame / fps)) < abs(
            previous["t"] - (start + frame / fps)
        ):
            bins[identity] = row
    histories = defaultdict(lambda: deque(maxlen=12))
    segments = defaultdict(int)
    for (frame, camera, key), row in sorted(bins.items()):
        time_s = start + frame / fps
        xy = np.array([row["x"], row["y"]])
        history = histories[key]
        reason = ""
        if history:
            dt = time_s - history[-1][0]
            if dt > 1.25:
                segments[key] += 1
                history.clear()
                reason = "source_gap"
        segmented = f"{key}@s{segments[key]:03d}"
        velocity = None
        if history and time_s - history[0][0] >= 0.2:
            t = np.array([r[0] for r in history] + [time_s])
            positions = np.array([r[1] for r in history] + [xy])
            centered = t - t.mean()
            velocity = (centered[:, None] * (positions - positions.mean(axis=0))).sum(axis=0) / (
                centered @ centered
            )
        history.append((time_s, xy.copy()))
        R = row["R"].copy()
        if velocity is not None:
            dt = time_s - row["t"]
            xy = xy + velocity * dt
            R += np.outer(velocity, velocity) * dt**2
        batches[frame].append(
            Observation(
                camera,
                segmented,
                row["t"],
                xy,
                R,
                row["confidence"],
                velocity,
                row["embedding"],
                row["causal_hsv"],
                dict(row, segment_key=segmented),
            )
        )
        audit.append(
            dict(
                frame=frame,
                camera=camera,
                original_key=key,
                local_key=segmented,
                source_frame=row["frame_id"],
                time_s=time_s,
                reason=reason,
                covariance_xx=R[0, 0],
                covariance_xy=R[0, 1],
                covariance_yy=R[1, 1],
            )
        )
    return dict(
        legacy=legacy,
        batches=batches,
        audit=audit,
        mapping=mapping,
        calibration=cal,
        start=start,
        end=end,
        fps=fps,
        frame_count=count,
        metadata=metadata,
        source_hashes=source_hashes,
    )
