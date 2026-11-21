"""Conservative public identities over one original-coordinate ByteTrack instance.

Predictions are display-only. Missing/uncertain identities never become observations.
An exit requires an observed directional crossing of an explicitly configured gate.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np
from roi_analysis import PERSON_CLASS_ID, PersonTracker, box_iou

OBSERVED = "observed"
MISSING = "temporarily_unobserved"
EXITED = "exited"
UNCERTAIN = "uncertain"
DEFAULT_CONFIG = Path(__file__).with_name("tracking_config.json")
TRACK_COLUMNS = [
    "frame",
    "time_sec",
    "track_id",
    "byte_track_id",
    "region",
    "state",
    "reason",
    "is_observed",
    "is_prediction",
    "position_source",
    "displayed",
    "retained",
    "confidence",
    "reportable_detection",
    "last_seen_time_sec",
    "time_since_seen_sec",
    "last_foot_x",
    "last_foot_y",
    "velocity_x_px_sec",
    "velocity_y_px_sec",
    "direction_x",
    "direction_y",
    "candidate_ids",
    "x1",
    "y1",
    "x2",
    "y2",
    "foot_x",
    "foot_y",
]


def load_settings(path=None):
    settings = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if path:
        overrides = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(overrides) - set(settings)
        if unknown:
            raise ValueError(f"Unknown tracking settings: {sorted(unknown)}")
        settings.update(overrides)
    for name, value in settings.items():
        if isinstance(value, bool) or isinstance(value, dict):
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not 0 < settings["candidate_conf"] <= settings["byte_low"] < settings["byte_high"] <= 1:
        raise ValueError("Require 0 < candidate_conf <= byte_low < byte_high <= 1")
    for name in (
        "reported_conf",
        "ball_conf",
        "new_identity_conf",
        "byte_new",
        "nms_iou",
        "byte_match",
        "velocity_alpha",
    ):
        if not 0 < settings[name] <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
    if settings["reported_conf"] < settings["candidate_conf"]:
        raise ValueError("reported_conf must not be below candidate_conf")
    if (
        not settings["prediction_sec"]
        <= settings["reconnect_sec"]
        <= min(settings["interior_timeout_sec"], settings["track_timeout_sec"])
    ):
        raise ValueError("Require prediction_sec <= reconnect_sec <= both missing timeouts")
    if settings["reconnect_sec"] <= 0 or settings["max_size_ratio"] <= 1:
        raise ValueError("Reconnect time must be positive and max_size_ratio must exceed 1")
    for name in ("region_confirm_frames", "exit_confirm_frames", "context_pixels"):
        if not isinstance(settings[name], int) or settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    return settings


def foot(box):
    return np.array([(box[0] + box[2]) / 2, box[3]], dtype=float)


class RegionMap:
    def __init__(self, config):
        self.polygons = {
            name: [np.asarray(p, np.float32) for p in polygons] for name, polygons in config.items()
        }
        for name, polygons in self.polygons.items():
            for polygon in polygons:
                if (
                    polygon.ndim != 2
                    or polygon.shape[1] != 2
                    or len(polygon) < 3
                    or not np.isfinite(polygon).all()
                    or abs(cv.contourArea(polygon)) < 1
                ):
                    raise ValueError(f"Invalid ground ROI polygon: {name}")

    def distances(self, point):
        return {
            name: max(
                (cv.pointPolygonTest(p, tuple(map(float, point)), True) for p in polygons),
                default=-math.inf,
            )
            for name, polygons in self.polygons.items()
        }

    def initial(self, point):
        distances = self.distances(point)
        inside = [(distance, name) for name, distance in distances.items() if distance >= 0]
        return max(inside)[1] if inside else "unassigned"

    def route_allowed(self, first, second, a, b):
        if first == second or "unassigned" in (first, second) or "track" in (first, second):
            return True
        # An unobserved interior-to-interior transfer must have a plausible track route.
        for t in np.linspace(0, 1, 25):
            if self.distances(a * (1 - t) + b * t).get("track", -math.inf) >= 0:
                return True
        return False


def validate_exit_boundaries(data, metadata):
    if data.get("version") != 1 or data.get("coordinate_system") != "original_video_pixels":
        raise ValueError("Unsupported exit-boundary format")
    saved = data.get("video", {})
    if saved.get("sha256") != metadata["sha256"] or saved.get("size") != metadata["size"]:
        raise ValueError("Exit boundaries belong to a different source video")
    gates = data.get("gates")
    if not isinstance(gates, list):
        raise ValueError("Exit boundaries need a gates list (empty means no confirmed exit gates)")
    names = set()
    for gate in gates:
        points = np.asarray([*gate["segment"], gate["inside_point"]], dtype=float)
        if points.shape != (3, 2) or not np.isfinite(points).all():
            raise ValueError("Each exit gate needs two endpoints and an inside reference point")
        if ((points < 0) | (points >= metadata["size"])).any():
            raise ValueError("Exit gate points must be inside the original frame")
        a, b, inside = points
        delta, reference = b - a, inside - a
        if np.linalg.norm(delta) < 5 or abs(delta[0] * reference[1] - delta[1] * reference[0]) < 1:
            raise ValueError("Exit gate is too short or its inside point is on the line")
        if not gate.get("name") or gate["name"] in names:
            raise ValueError("Exit gate names must be nonempty and unique")
        names.add(gate["name"])
    return gates


class ExitGate:
    def __init__(self, data):
        self.name = data["name"]
        self.a, self.b = np.asarray(data["segment"], dtype=float)
        delta = self.b - self.a
        self.normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
        if np.dot(np.asarray(data["inside_point"]) - self.a, self.normal) < 0:
            self.normal *= -1

    def side(self, point):
        return float(np.dot(point - self.a, self.normal))

    def crossed(self, before, after, margin, endpoint_tolerance):
        d0, d1 = self.side(before), self.side(after)
        if d0 < margin or d1 > -margin:
            return False
        crossing = before + d0 / (d0 - d1) * (after - before)
        delta = self.b - self.a
        t = float(np.dot(crossing - self.a, delta) / np.dot(delta, delta))
        tolerance = endpoint_tolerance / np.linalg.norm(delta)
        return -tolerance <= t <= 1 + tolerance

    def outside(self, point, margin, endpoint_tolerance, band):
        delta = self.b - self.a
        t = float(np.dot(point - self.a, delta) / np.dot(delta, delta))
        tolerance = endpoint_tolerance / np.linalg.norm(delta)
        return -band <= self.side(point) <= -margin and -tolerance <= t <= 1 + tolerance


def exit_observation_regions(gates, size, band, endpoint_tolerance):
    """Observe both sides of physical gates even when they lie outside sport ROIs."""
    w, h = size
    border = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    result = {}
    for data in gates:
        a, b = np.asarray(data["segment"], dtype=float)
        tangent = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-tangent[1], tangent[0]])
        a, b = a - tangent * endpoint_tolerance, b + tangent * endpoint_tolerance
        polygon = np.float32(
            [a + normal * band, b + normal * band, b - normal * band, a - normal * band]
        )
        _, clipped = cv.intersectConvexConvex(polygon, border)
        if clipped is not None and len(clipped) >= 3:
            result[f"exit_gate:{data['name']}"] = [np.rint(clipped.reshape(-1, 2)).astype(np.int32)]
    return result


@dataclass
class PersonMemory:
    identity: int
    bbox: np.ndarray
    last_seen: float
    last_frame: int
    region: str
    confidence: float
    byte_id: int | None
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    state: str = OBSERVED
    observations: int = 1
    pending_region: str = ""
    pending_region_count: int = 0
    pending_gate: str = ""
    gate_count: int = 0
    gate_inside: dict = field(default_factory=dict)

    def predicted_box(self, now, horizon):
        delta = self.velocity * min(max(0, now - self.last_seen), horizon)
        return self.bbox + [delta[0], delta[1], delta[0], delta[1]]


class SpatialTracker:
    def __init__(self, fps, regions, settings=None, gates=None, byte_tracker=None):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("FPS must be finite and positive")
        self.fps = fps
        self.settings = settings or load_settings()
        s = self.settings
        self.byte = (
            byte_tracker
            if byte_tracker is not None
            else PersonTracker(
                fps,
                high=s["byte_high"],
                low=s["byte_low"],
                new=s["byte_new"],
                buffer_sec=s["byte_buffer_sec"],
                match=s["byte_match"],
                fuse_score=s["byte_fuse_score"],
            )
        )
        self.regions = RegionMap(regions)
        self.gates = [ExitGate(gate) for gate in (gates or [])]
        self.memories = {}
        self.next_id = 1
        self.last_frame = -1
        self.events = []
        self.counts = {}

    def _cost(self, memory, detection, now):
        s = self.settings
        age = now - memory.last_seen
        if age > s["reconnect_sec"] + 1e-9:
            return math.inf
        a, b = memory.bbox, np.asarray(detection["bbox"], dtype=float)
        dimensions_a = np.maximum(a[2:] - a[:2], 1)
        dimensions_b = np.maximum(b[2:] - b[:2], 1)
        ratios = np.maximum(dimensions_a / dimensions_b, dimensions_b / dimensions_a)
        if ratios.max() > s["max_size_ratio"]:
            return math.inf
        previous, current = foot(a), foot(b)
        height = (dimensions_a[1] + dimensions_b[1]) / 2
        reach = s["distance_base_px"] + height * s["speed_heights_per_sec"] * age
        if np.linalg.norm(current - previous) > reach:
            return math.inf
        region = self.regions.initial(current)
        if not self.regions.route_allowed(memory.region, region, previous, current):
            return math.inf
        expected = foot(memory.predicted_box(now, s["reconnect_sec"]))
        residual = float(np.linalg.norm(current - expected) / max(reach, 1))
        displacement = current - previous
        direction_cost = 0.0
        if (
            np.linalg.norm(memory.velocity) > height * s["direction_min_speed_heights_sec"]
            and np.linalg.norm(displacement) > s["direction_min_displacement_px"]
        ):
            cosine = np.dot(memory.velocity, displacement) / (
                np.linalg.norm(memory.velocity) * np.linalg.norm(displacement)
            )
            direction_cost = (1 - float(np.clip(cosine, -1, 1))) / 2
        cost = (
            0.60 * residual
            + 0.20 * float(np.log(ratios).mean())
            + 0.15 * direction_cost
            + 0.05 * age / s["reconnect_sec"]
        )
        cost -= 0.05 * box_iou(a, b)
        if memory.byte_id is not None and memory.byte_id == detection.get("track_id"):
            cost -= s["byte_hint_bonus"]
        return max(0.0, cost)

    def _region_update(self, memory, point, frame):
        s = self.settings
        distances = self.regions.distances(point)
        candidate = self.regions.initial(point)
        if (
            candidate == memory.region
            or candidate == "unassigned"
            or distances.get(candidate, -math.inf) < s["region_margin_px"]
            or distances.get(memory.region, -math.inf) > -s["region_margin_px"]
        ):
            memory.pending_region = ""
            memory.pending_region_count = 0
            return
        if candidate == memory.pending_region and frame == memory.last_frame + 1:
            memory.pending_region_count += 1
        else:
            memory.pending_region, memory.pending_region_count = candidate, 1
        if memory.pending_region_count >= s["region_confirm_frames"]:
            old = memory.region
            memory.region = candidate
            memory.pending_region, memory.pending_region_count = "", 0
            self.events.append(
                {
                    "frame": frame,
                    "track_id": memory.identity,
                    "event": "region_change",
                    "detail": f"{old}->{candidate}",
                }
            )

    def _exit_update(self, memory, before, after, frame):
        s = self.settings
        for gate in self.gates:
            if gate.side(before) >= s["exit_margin_px"]:
                memory.gate_inside[gate.name] = before.copy()
            if gate.side(after) >= s["exit_margin_px"]:
                memory.gate_inside[gate.name] = after.copy()
            if memory.pending_gate == gate.name:
                if gate.side(after) <= -s["exit_margin_px"] and frame == memory.last_frame + 1:
                    memory.gate_count += 1
                else:
                    memory.pending_gate, memory.gate_count = "", 0
            anchor = memory.gate_inside.get(gate.name)
            if (
                not memory.pending_gate
                and anchor is not None
                and gate.crossed(
                    anchor, after, s["exit_margin_px"], s["exit_endpoint_tolerance_px"]
                )
            ):
                memory.pending_gate, memory.gate_count = gate.name, 1
            if memory.pending_gate == gate.name and memory.gate_count >= s["exit_confirm_frames"]:
                return gate.name
        return ""

    def _row(
        self,
        memory,
        frame,
        now,
        *,
        observed=False,
        prediction=False,
        displayed=False,
        reason="",
        retained=True,
        candidates=(),
    ):
        box = (
            memory.predicted_box(now, self.settings["prediction_sec"])
            if prediction
            else memory.bbox
        )
        if prediction:
            h, w = self.shape
            displayed = bool(
                displayed and box[2] >= 0 and box[3] >= 0 and box[0] < w and box[1] < h
            )
        point = foot(box)
        last_foot = foot(memory.bbox)
        speed = np.linalg.norm(memory.velocity)
        direction = memory.velocity / speed if speed > 0 else np.zeros(2)
        return {
            "frame": frame,
            "time_sec": now,
            "track_id": memory.identity,
            "byte_track_id": memory.byte_id,
            "region": memory.region,
            "state": memory.state,
            "reason": reason,
            "is_observed": observed,
            "is_prediction": prediction,
            "position_source": "detection"
            if observed
            else ("prediction" if prediction else "last_observed"),
            "displayed": displayed,
            "retained": retained,
            "confidence": memory.confidence if observed else "",
            "reportable_detection": observed
            and memory.confidence >= self.settings["reported_conf"],
            "last_seen_time_sec": memory.last_seen,
            "time_since_seen_sec": max(0, now - memory.last_seen),
            "last_foot_x": last_foot[0],
            "last_foot_y": last_foot[1],
            "velocity_x_px_sec": memory.velocity[0],
            "velocity_y_px_sec": memory.velocity[1],
            "direction_x": direction[0],
            "direction_y": direction[1],
            "candidate_ids": json.dumps(list(candidates)),
            **dict(zip(("x1", "y1", "x2", "y2"), map(float, box), strict=True)),
            "foot_x": point[0],
            "foot_y": point[1],
        }

    def update(self, frame, detections, shape, image=None):
        if frame != self.last_frame + 1:
            raise ValueError(
                "Call update exactly once per consecutive video frame, including empty frames"
            )
        self.last_frame = frame
        self.shape = shape
        now = frame / self.fps
        s = self.settings
        items = [
            dict(item)
            for item in detections
            if item.get("class_id", PERSON_CLASS_ID) == PERSON_CLASS_ID
        ]
        self.byte.update(items, shape, image)
        rows = []
        # Retention expiry is uncertainty, never a fabricated exit.
        for identity, memory in list(self.memories.items()):
            timeout = (
                s["interior_timeout_sec"]
                if memory.region in ("football", "basketball")
                else s["track_timeout_sec"]
            )
            if now - memory.last_seen > timeout + 1e-9:
                memory.state = UNCERTAIN
                rows.append(self._row(memory, frame, now, reason="missing_timeout", retained=False))
                self.events.append(
                    {
                        "frame": frame,
                        "track_id": identity,
                        "event": "missing_timeout",
                        "detail": "identity retired; exit unconfirmed",
                    }
                )
                del self.memories[identity]
        memories = list(self.memories.values())
        costs = np.array(
            [[self._cost(memory, item, now) for item in items] for memory in memories], dtype=float
        ).reshape(len(memories), len(items))
        eligible = costs <= s["max_match_cost"]
        initial_eligible = eligible.copy()
        # Preserve reliable ongoing ByteTrack assignments before searching the lost
        # pool. A broadly gated old missing person must not destabilize a currently
        # observed identity. Competing recent observations still veto this anchor.
        matches = []
        for i, memory in enumerate(memories):
            if memory.state != OBSERVED or memory.last_frame != frame - 1 or memory.byte_id is None:
                continue
            for j, item in enumerate(items):
                if not eligible[i, j] or item.get("track_id") != memory.byte_id:
                    continue
                if box_iou(memory.bbox, item["bbox"]) < s["continuity_iou"]:
                    continue
                expected = foot(memory.predicted_box(now, s["reconnect_sec"]))
                height = max(1, memory.bbox[3] - memory.bbox[1])
                if (
                    np.linalg.norm(foot(item["bbox"]) - expected)
                    > height * s["continuity_position_heights"]
                ):
                    continue
                recent_competitor = any(
                    k != i
                    and other.state == OBSERVED
                    and other.last_frame == frame - 1
                    and eligible[k, j]
                    and costs[k, j] - costs[i, j] < s["ambiguity_margin"]
                    for k, other in enumerate(memories)
                )
                detection_competitor = any(
                    k != j
                    and eligible[i, k]
                    and (
                        items[k]["conf"] >= s["reported_conf"]
                        or items[k].get("track_id") is not None
                    )
                    and costs[i, k] - costs[i, j] < s["ambiguity_margin"]
                    for k in range(len(items))
                )
                if recent_competitor or detection_competitor:
                    continue
                matches.append((i, j))
                eligible[i, :] = False
                eligible[:, j] = False
                break
        anchored_columns = {j for _, j in matches}
        blocked_rows = {
            i for i in range(len(memories)) if any(initial_eligible[i, j] for j in anchored_columns)
        }
        ambiguous_rows, ambiguous_columns = set(), set()
        for i in range(len(memories)):
            columns = np.flatnonzero(eligible[i])
            if len(columns) > 1:
                values = sorted(costs[i, columns])
                if values[1] - values[0] < s["ambiguity_margin"]:
                    ambiguous_rows.add(i)
                    ambiguous_columns.update(columns)
        for j in range(len(items)):
            indices = np.flatnonzero(eligible[:, j])
            if len(indices) > 1:
                values = sorted(costs[indices, j])
                if values[1] - values[0] < s["ambiguity_margin"]:
                    ambiguous_columns.add(j)
                    ambiguous_rows.update(indices)
        # Only mutually best, unambiguous, one-to-one matches are accepted.
        remaining_costs = np.where(eligible, costs, math.inf)
        for i in range(len(memories)):
            if i in ambiguous_rows or not eligible[i].any():
                continue
            j = int(np.argmin(remaining_costs[i]))
            if j in ambiguous_columns or int(np.argmin(remaining_costs[:, j])) != i:
                continue
            matches.append((i, j))
        matched_rows, matched_columns = set(), set()
        retired = set()
        for i, j in matches:
            memory, item = memories[i], items[j]
            old_point, current = foot(memory.bbox), foot(item["bbox"])
            age = now - memory.last_seen
            if frame > memory.last_frame + 1:
                self.events.append(
                    {
                        "frame": frame,
                        "track_id": memory.identity,
                        "event": "reconnected",
                        "detail": f"gap_sec={age:.3f}",
                    }
                )
            gate = self._exit_update(memory, old_point, current, frame)
            self._region_update(memory, current, frame)
            if age > 0:
                velocity = (current - old_point) / age
                alpha = s["velocity_alpha"]
                memory.velocity = alpha * velocity + (1 - alpha) * memory.velocity
            memory.bbox = np.asarray(item["bbox"], dtype=float)
            memory.last_seen, memory.last_frame = now, frame
            memory.byte_id, memory.confidence = item.get("track_id"), item["conf"]
            memory.state = EXITED if gate else OBSERVED
            memory.observations += 1
            rows.append(
                self._row(
                    memory,
                    frame,
                    now,
                    observed=True,
                    displayed=True,
                    reason=f"exit_gate:{gate}" if gate else "matched",
                    retained=not bool(gate),
                )
            )
            if gate:
                retired.add(memory.identity)
                self.events.append(
                    {
                        "frame": frame,
                        "track_id": memory.identity,
                        "event": "exit_confirmed",
                        "detail": gate,
                    }
                )
            matched_rows.add(i)
            matched_columns.add(j)
        for i, memory in enumerate(memories):
            if i in matched_rows:
                continue
            age = now - memory.last_seen
            expired_wait = age > s["reconnect_sec"] + 1e-9
            ambiguous = (
                memory.state == UNCERTAIN
                or i in ambiguous_rows
                or i in blocked_rows
                or bool(eligible[i].any())
                or expired_wait
            )
            memory.state = UNCERTAIN if ambiguous else MISSING
            memory.pending_region, memory.pending_region_count = "", 0
            predict = not ambiguous and age <= s["prediction_sec"] + 1e-9
            rows.append(
                self._row(
                    memory,
                    frame,
                    now,
                    prediction=predict,
                    displayed=predict,
                    reason=(
                        "reconnect_window_expired"
                        if expired_wait
                        else "ambiguous_association"
                        if ambiguous
                        else "detection_missing"
                    ),
                )
            )
        for j, item in enumerate(items):
            if j in matched_columns:
                continue
            candidates = [memories[i].identity for i in np.flatnonzero(eligible[:, j])]
            outside = any(
                gate.outside(
                    foot(item["bbox"]),
                    s["exit_margin_px"],
                    s["exit_endpoint_tolerance_px"],
                    s["exit_observation_band_px"],
                )
                for gate in self.gates
            )
            if not candidates and not outside and item["conf"] >= s["new_identity_conf"]:
                memory = PersonMemory(
                    self.next_id,
                    np.asarray(item["bbox"], dtype=float),
                    now,
                    frame,
                    self.regions.initial(foot(item["bbox"])),
                    item["conf"],
                    item.get("track_id"),
                )
                self.next_id += 1
                self.memories[memory.identity] = memory
                rows.append(
                    self._row(
                        memory,
                        frame,
                        now,
                        observed=True,
                        displayed=True,
                        reason="initial_observation",
                    )
                )
                self.events.append(
                    {
                        "frame": frame,
                        "track_id": memory.identity,
                        "event": "registered",
                        "detail": memory.region,
                    }
                )
            else:
                memory = PersonMemory(
                    0,
                    np.asarray(item["bbox"], dtype=float),
                    now,
                    frame,
                    self.regions.initial(foot(item["bbox"])),
                    item["conf"],
                    item.get("track_id"),
                    state=UNCERTAIN,
                )
                row = self._row(
                    memory,
                    frame,
                    now,
                    observed=True,
                    displayed=True,
                    retained=False,
                    reason=(
                        "outside_exit_boundary"
                        if outside
                        else "ambiguous_association"
                        if candidates
                        else "weak_new_detection"
                    ),
                    candidates=candidates,
                )
                row["track_id"] = None
                rows.append(row)
        for identity in retired:
            del self.memories[identity]
        self.counts = {
            "observed": sum(
                row["is_observed"]
                and row["reportable_detection"]
                and row["state"] != EXITED
                and row["reason"] != "outside_exit_boundary"
                for row in rows
            ),
            "weak_observations": sum(
                row["is_observed"]
                and not row["reportable_detection"]
                and row["state"] != EXITED
                and row["reason"] != "outside_exit_boundary"
                for row in rows
            ),
            "missing_retained": sum(not row["is_observed"] and row["retained"] for row in rows),
            "predicted_displayed": sum(row["is_prediction"] and row["displayed"] for row in rows),
            "uncertain_observations": sum(
                row["is_observed"] and row["state"] == UNCERTAIN for row in rows
            ),
        }
        return rows


def draw_spatial_tracks(image, rows, counts, gates=()):
    image = image.copy()
    for data in gates:
        a, b = np.rint(data["segment"]).astype(int)
        cv.line(image, tuple(a), tuple(b), (0, 0, 255), 2)
    for row in rows:
        if not row["displayed"]:
            continue
        x1, y1, x2, y2 = (round(row[name]) for name in ("x1", "y1", "x2", "y2"))
        prediction = row["is_prediction"]
        color = (
            (255, 0, 255)
            if prediction
            else ((0, 190, 255) if row["state"] == UNCERTAIN else (70, 255, 70))
        )
        if prediction:
            for a, b in [
                ((x1, y1), (x2, y1)),
                ((x2, y1), (x2, y2)),
                ((x2, y2), (x1, y2)),
                ((x1, y2), (x1, y1)),
            ]:
                delta = np.array(b) - a
                length = max(1, int(np.linalg.norm(delta)))
                for start in range(0, length, 10):
                    p = np.rint(np.array(a) + delta * start / length).astype(int)
                    q = np.rint(np.array(a) + delta * min(start + 5, length) / length).astype(int)
                    cv.line(image, tuple(p), tuple(q), color, 2)
        else:
            cv.rectangle(image, (x1, y1), (x2, y2), color, 2)
        identity = row["track_id"] if row["track_id"] is not None else "?"
        # Full state and region remain in CSV; compact labels keep crowds readable.
        label = f"ID {identity}"
        if prediction:
            label += f" P +{row['time_since_seen_sec']:.2f}s"
        elif row["state"] == EXITED:
            label += " EXIT"
        cv.putText(
            image, label, (max(0, x1), max(55, y1 - 5)), cv.FONT_HERSHEY_SIMPLEX, 0.4, color, 1
        )
    text = (
        f"Observed {counts['observed']}  Weak {counts['weak_observations']}  "
        f"Missing held {counts['missing_retained']}  "
        f"Predicted {counts['predicted_displayed']}  Uncertain {counts['uncertain_observations']}"
    )
    cv.rectangle(image, (0, 0), (image.shape[1], 38), (20, 20, 20), -1)
    cv.putText(image, text, (12, 26), cv.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    return image
