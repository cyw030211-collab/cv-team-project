"""Load the team pipeline's immutable output and audit its coverage."""
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def load_json(path):
    return path and json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass(frozen=True)
class Observation:
    global_id: int
    segment: int
    camera: str
    local_key: str
    xy: tuple[float, float]
    raw_xy: tuple[float, float]
    uncertainty_m: float


def contour(values):
    array = np.asarray(values, np.float32)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < 3 or not np.isfinite(array).all():
        raise ValueError(f"Invalid polygon: {values!r}")
    if cv2.contourArea(array) <= 0:
        raise ValueError("Polygon has no area")
    return array


def distance(polygon, xy):
    return cv2.pointPolygonTest(polygon, tuple(map(float, xy)), True)


def contains(zone, xy):
    return (zone["contour"] is not None and distance(zone["contour"], xy) >= 0
            and all(distance(hole, xy) < 0 for hole in zone["hole_contours"]))


def resolve_zones(config, calibration):
    zones = {}
    for source in config["zones"]:
        zone = dict(source)
        points = zone["polygon"]
        if points == "calibration:regions.soccer":
            points = calibration["regions"]["soccer"]
        zone["contour"] = contour(points) if points is not None else None
        zone["hole_contours"] = [contour(hole) for hole in zone.get("holes", [])]
        zone["available"] = bool(zone["contour"] is not None and zone["observations_validated"])
        if zone["kind"] == "court":
            zone["halves"] = {name: contour(zone[name]) if zone.get(name) is not None else None
                              for name in ("left", "right")}
        if zone["id"] in zones:
            raise ValueError(f"Duplicate zone ID: {zone['id']}")
        zones[zone["id"]] = zone
    return zones


def load_dataset(source: Path):
    map_dir = source / "map"
    mapping = load_json(map_dir / "global_id_mapping.json")
    calibration = load_json(map_dir / "world_calibration.json")
    fps = float(mapping["fps"])
    start, end = float(mapping["start_s"]), float(mapping["end_s"])
    if not (math.isfinite(fps) and math.isfinite(start) and math.isfinite(end) and fps > 0 and end > start):
        raise ValueError("Invalid saved time axis")
    frame_count = math.floor((end - start) * fps + 1e-8) + 1
    observed = defaultdict(dict)
    states = Counter()
    invalid = 0
    source_rows = rows(map_dir / "final_tracks.csv")
    identity = mapping["mapping"]
    for row in source_rows:
        status = row["status"]
        states[status] += 1
        if status != "measured" or row["observed"] != "1" or row["is_interpolated"] != "0":
            continue
        frame, gid = int(row["frame"]), int(row["global_id"])
        local = row["local_key"]
        if not 0 <= frame < frame_count or identity.get(local) != gid:
            raise ValueError(f"Saved timeline or ID mapping mismatch in frame {frame}, key {local}")
        if gid in observed[frame]:
            raise ValueError(f"Repeated global ID {gid} in frame {frame}; inspect source data")
        xy = float(row["x_m"]), float(row["y_m"])
        raw_xy = float(row["x_raw"]), float(row["y_raw"])
        uncertainty = float(row["position_uncertainty"]) if row["position_uncertainty"] else None
        if not all(math.isfinite(v) for v in (*xy, *raw_xy)):
            invalid += 1
            continue
        if uncertainty is not None and (not math.isfinite(uncertainty) or uncertainty < 0):
            uncertainty = None
        observed[frame][gid] = Observation(gid, int(row["segment"]), row["camera"], local, xy, raw_xy, uncertainty)
    ambiguity = defaultdict(set)
    unmatched = 0
    for row in rows(source / "merged/ambiguous_matches.csv"):
        if not row["frame"]:
            unmatched += 1
            continue
        a, b = (identity.get(row[c]) for c in ("wide", "zoom"))
        if a is not None and b is not None and a != b:
            ambiguity[int(row["frame"])].add(tuple(sorted((a, b))))
    return {
        "source": source, "fps": fps, "start": start, "end": end, "frame_count": frame_count,
        "mapping": mapping, "calibration": calibration, "map_config": load_json(map_dir / "field_map_config.json"),
        "observed": observed, "states": dict(states), "invalid_observations": invalid,
        "ambiguity": ambiguity, "untimed_candidates": unmatched,
        "recorded_duplicates": rows(source / "merged/duplicate_tracks.csv"),
    }


def audit_sources(dataset):
    source = dataset["source"]
    result = {}
    for camera in ("wide", "zoom"):
        raw = rows(source / camera / f"{camera}_raw_tracks.csv")
        rejected = rows(source / "world_tracks" / f"{camera}_rejected_tracks.csv")
        roi = load_json(source / camera / f"{camera}_roi_used.json")
        result[camera] = {
            "raw_person_rows": sum(row["class_id"] == "0" for row in raw),
            "raw_local_ids": len({row["local_key"] for row in raw}),
            "roi_kept_rows": sum(row["is_kept"] == "1" for row in raw),
            "rejected_reasons": dict(Counter(row["reason"] for row in rejected)),
            "camera_specific_roi": roi,
        }
    return result
