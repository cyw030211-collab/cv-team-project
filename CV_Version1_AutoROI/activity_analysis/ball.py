"""Independent metric ball interface and causal possession/interaction evidence.

Moneyball's nearest-feet/confirmation/expiry ideas, reimplemented using seconds,
metres, explicit missing data and camera validation. No invented observations.
"""

import csv
import math
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BallObservation:
    time_s: float
    ball_id: str
    x_m: float
    y_m: float
    camera: str
    confidence: float
    ground_validated: bool


def load_balls(path):
    if path is None:
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = set(BallObservation.__dataclass_fields__)
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Ball CSV requires {sorted(required)}")
        result, seen = [], set()
        for row in reader:
            o = BallObservation(
                float(row["time_s"]),
                row["ball_id"],
                float(row["x_m"]),
                float(row["y_m"]),
                row["camera"],
                float(row["confidence"]),
                row["ground_validated"].lower() in ("1", "true"),
            )
            if not all(math.isfinite(v) for v in (o.time_s, o.x_m, o.y_m, o.confidence)):
                raise ValueError("Ball coordinates/time/confidence must be finite")
            if not 0 <= o.confidence <= 1 or not o.ball_id or not o.camera:
                raise ValueError("Invalid ball confidence, ID or camera")
            key = (o.time_s, o.ball_id)
            if key in seen:
                raise ValueError(
                    "Duplicate simultaneous ball identity; fuse validated views upstream"
                )
            seen.add(key)
            result.append(o)
    return sorted(result, key=lambda o: (o.time_s, o.ball_id))


def project_candidate(pixel_xy, homography, *, ground_validated=False):
    """Detector boundary: projection alone does not validate an airborne ball."""
    h = np.asarray(homography, float)
    if h.shape != (3, 3) or not np.isfinite(h).all():
        raise ValueError("A finite 3x3 camera-to-ground homography is required")
    p = h @ np.array([*pixel_xy, 1.0])
    if abs(p[2]) < 1e-10 or not np.isfinite(p).all():
        raise ValueError("Projection is at infinity")
    return (float(p[0] / p[2]), float(p[1] / p[2]), bool(ground_validated))


def detect_candidates(frame, detector, homography):
    """Injected detector returns (pixel_x, pixel_y, score); no model is installed.

    Candidate outputs remain unvalidated and cannot become possession evidence
    until reviewed as ground-plane detections. Tracking ball IDs is an explicit
    producer responsibility: do not join different balls by nearest position.
    """
    result = []
    for x, y, score in detector(frame):
        xy = project_candidate((x, y), homography)
        result.append(dict(x_m=xy[0], y_m=xy[1], confidence=float(score), ground_validated=False))
    return result


class Possession:
    def __init__(self, cfg):
        self.cfg = cfg
        self.states = {}
        self.transfers = deque()
        self.all_transfers = []
        self.contacts = deque()
        self.rows = []
        self.last_t = None

    def update(self, t, balls, features, sync_verified):
        if self.last_t is not None and t <= self.last_t:
            raise ValueError("Possession timestamps must strictly increase")
        self.last_t = t
        cfg = self.cfg
        live = {}
        for ball in balls:
            if ball.time_s > t + 1e-8 or t - ball.time_s > cfg["max_gap_s"]:
                raise ValueError("Ball sample is future or stale")
            if ball.ball_id in live:
                raise ValueError("Duplicate ball in analysis update")
            live[ball.ball_id] = ball
        for bid in sorted(set(self.states) | set(live)):
            state = self.states.setdefault(
                bid,
                dict(
                    candidate=None,
                    since=t,
                    owner=None,
                    last_seen=-math.inf,
                    last_confirmed=-math.inf,
                    previous=None,
                ),
            )
            ball = live.get(bid)
            candidate = None
            status = "missing"
            if ball is not None:
                status = "unvalidated_ground_or_confidence"
                if ball.ground_validated and ball.confidence >= cfg["ball_min_confidence"]:
                    distances = sorted(
                        (math.hypot(f["x_m"] - ball.x_m, f["y_m"] - ball.y_m), f["segment_key"])
                        for f in features.values()
                        if f["valid"] and (sync_verified or f["camera"] == ball.camera)
                    )
                    if distances and distances[0][0] <= cfg["ball_distance_m"]:
                        if (
                            len(distances) == 1
                            or distances[1][0] - distances[0][0] >= cfg["ball_tie_margin_m"]
                        ):
                            candidate = distances[0][1]
                            status = "candidate"
                        else:
                            status = "ambiguous_nearest_person"
                    else:
                        status = "no_nearby_person"
            if candidate is None:
                state["candidate"] = None
            else:
                if (
                    candidate != state["candidate"]
                    or t - state["last_seen"] > cfg["max_gap_s"] + 1e-8
                ):
                    state.update(candidate=candidate, since=t)
                state["last_seen"] = t
                if t - state["since"] >= cfg["ball_confirm_s"] - 1e-8:
                    old = state["owner"]
                    if old != candidate:
                        if (
                            old is not None
                            and t - state["last_confirmed"] <= cfg["ball_transfer_gap_s"]
                        ):
                            transfer = dict(time_s=t, ball_id=bid, from_key=old, to_key=candidate)
                            self.transfers.append(transfer)
                            self.all_transfers.append(transfer)
                        state["owner"] = candidate
                    state["last_confirmed"] = t
                    self.contacts.append((t, bid, candidate))
                    status = "confirmed_proximity_owner"
            held = (
                state["owner"] if t - state["last_confirmed"] <= cfg["ball_hold_s"] + 1e-8 else None
            )
            # A held owner is display state only, never a new contact/transfer.
            self.rows.append(
                dict(
                    time_s=t,
                    ball_id=bid,
                    owner_key=held,
                    observed=ball is not None,
                    status=status,
                    held=held is not None and status != "confirmed_proximity_owner",
                )
            )
            if t - state["last_confirmed"] > cfg["ball_transfer_gap_s"]:
                state["owner"] = None
            if ball is None and t - state["last_seen"] > cfg["activity_window_s"]:
                del self.states[bid]
        for queue in (self.contacts, self.transfers):
            while (
                queue
                and t - (queue[0][0] if isinstance(queue[0], tuple) else queue[0]["time_s"])
                > cfg["activity_window_s"]
            ):
                queue.popleft()
        return self

    def evidence(self, members):
        transfers = [
            e for e in self.transfers if e["from_key"] in members and e["to_key"] in members
        ]
        # Each independent ball must support repeated exchanges on its own.
        counts, owners = defaultdict(int), defaultdict(set)
        for e in transfers:
            counts[e["ball_id"]] += 1
            owners[e["ball_id"]].update((e["from_key"], e["to_key"]))
        supported = [
            bid
            for bid in counts
            if counts[bid] >= self.cfg["soccer_min_transfers"]
            and len(owners[bid]) >= self.cfg["soccer_min_owners"]
        ]
        return dict(
            supported=bool(supported),
            transfers=len(transfers),
            owners=len(set().union(*(owners[b] for b in owners))) if owners else 0,
            ball_ids=sorted(supported),
        )
