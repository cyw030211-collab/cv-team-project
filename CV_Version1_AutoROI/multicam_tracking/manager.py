"""Persistent aliases, one-to-one association, lifecycle and explicit ambiguity."""

from collections import defaultdict, deque
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .numerics import MotionFilter, cosine, intersection, mahalanobis


@dataclass
class Observation:
    camera: str
    key: str
    t: float
    xy: np.ndarray
    R: np.ndarray
    confidence: float = 1.0
    velocity: np.ndarray | None = None
    embedding: np.ndarray | None = None
    hsv: np.ndarray | None = None
    raw: dict = field(default_factory=dict)


@dataclass
class Settings:
    metric: str = "mahalanobis"
    reid: bool = True
    fuse: bool = True
    max_age_s: float = 1.5
    confirm_hits: int = 3
    confirm_span_s: float = 0.15
    alias_hits: int = 4
    alias_span_s: float = 0.15
    gate_m: float = 1.5
    absolute_gate_m: float = 2.0
    nis_gate: float = 9.21
    velocity_gate_mps: float = 3.0
    embedding_gate: float = 0.45
    margin: float = 0.18
    sync_status: str = "unknown"
    sync_sigma_s: float | None = None
    max_sync_sigma_s: float = 0.08
    allow_bounded_estimate: bool = False

    def cross_allowed(self):
        return self.sync_status == "verified" or (
            self.allow_bounded_estimate
            and self.sync_status == "bounded_estimate"
            and self.sync_sigma_s is not None
            and self.sync_sigma_s <= self.max_sync_sigma_s
        )


@dataclass
class Track:
    gid: int
    filter: MotionFilter
    first: float
    last: float
    hits: int = 1
    aliases: set = field(default_factory=set)
    occupied: set = field(default_factory=set)
    history: deque = field(default_factory=lambda: deque(maxlen=30))
    embedding: np.ndarray | None = None
    hsv: np.ndarray | None = None
    now: list = field(default_factory=list)


class Manager:
    def __init__(self, settings=None):
        self.cfg = settings or Settings()
        self.tracks = {}
        self.parent = {}
        self.binding = {}
        self.evidence = {}
        self.next_id = 1
        self.logs = []
        self.outputs = []
        self.assignments = []
        self.routes = {}
        self.binding_strikes = {}

    def root(self, gid):
        while gid in self.parent:
            gid = self.parent[gid]
        return gid

    def log(self, frame, event, **values):
        self.logs.append(dict(frame=frame, event=event, **values))

    def _distance(self, a, b, delta=None):
        cfg = self.cfg
        delta = a.filter.x[:2] - b.filter.x[:2] if delta is None else delta
        distance = float(np.linalg.norm(delta))
        if distance > cfg.absolute_gate_m:
            return None
        cov = a.filter.P[:2, :2] + b.filter.P[:2, :2]
        speed = max(np.linalg.norm(a.filter.x[2:]), np.linalg.norm(b.filter.x[2:]))
        sigma = cfg.sync_sigma_s or 0
        # A bounded temporal term, never an unbounded matching-radius override.
        cov = cov + np.eye(2) * min(0.5, speed * sigma) ** 2
        nis = mahalanobis(delta, cov)
        if cfg.metric == "mahalanobis":
            if nis > cfg.nis_gate:
                return None
            cost = np.sqrt(nis / cfg.nis_gate)
        else:
            if distance > cfg.gate_m:
                return None
            cost = distance / cfg.gate_m
        if min(a.hits, b.hits) >= 5:
            change = float(np.linalg.norm(a.filter.x[2:] - b.filter.x[2:]))
            if change > cfg.velocity_gate_mps:
                return None
            cost += 0.15 * change / cfg.velocity_gate_mps
        appearance = cosine(a.embedding, b.embedding) if cfg.reid else None
        if appearance is not None:
            if appearance > cfg.embedding_gate:
                return None
            cost += 0.20 * appearance
        elif a.hsv is not None and b.hsv is not None:
            cost += 0.10 * float(np.abs(a.hsv - b.hsv).sum() / 2)
        return float(cost), distance, nis

    def _birth(self, obs, frame, time_s):
        gid = self.next_id
        self.next_id += 1
        t = Track(gid, MotionFilter(obs.xy, obs.R, time_s), time_s, time_s)
        t.aliases.add(obs.key)
        self.tracks[gid] = t
        self.binding[obs.key] = gid
        self.log(frame, "birth", global_id=gid, local_key=obs.key, status="tentative")
        return t

    def step(self, observations, frame, time_s):
        cfg = self.cfg
        for gid, track in list(self.tracks.items()):
            if time_s - track.last > cfg.max_age_s:
                self.log(frame, "dormant", global_id=gid, last_s=track.last)
                del self.tracks[gid]
                continue
            track.filter.predict(time_s)
            track.now = []
        for original in sorted(observations, key=lambda o: (o.camera, o.key)):
            source_key = original.key
            obs = replace(original, key=self.routes.get(source_key, source_key))
            gid = self.root(self.binding[obs.key]) if obs.key in self.binding else None
            track = self.tracks.get(gid)
            retired_binding = gid is not None and track is None
            if track is not None:
                displacement = obs.xy - track.filter.x[:2]
                plausible = (
                    np.linalg.norm(displacement) <= cfg.absolute_gate_m
                    and mahalanobis(displacement, track.filter.P[:2, :2] + obs.R) <= 25
                )
                same_camera = any(o.camera == obs.camera for o in track.now)
                if not plausible and not same_camera:
                    first, last, hits = self.binding_strikes.get(source_key, (time_s, time_s, 0))
                    if time_s - last > 0.2:
                        first, hits = time_s, 0
                    hits += 1
                    self.binding_strikes[source_key] = (first, time_s, hits)
                    if hits < 3 or time_s - first + 1e-8 < cfg.confirm_span_s:
                        self.log(
                            frame,
                            "rejected_measurement",
                            global_id=gid,
                            local_key=obs.key,
                            reason="isolated_innovation_preserve_identity",
                        )
                        track.occupied.add((obs.camera, frame))
                        self.assignments.append(
                            dict(
                                frame=frame,
                                time_s=time_s,
                                camera=obs.camera,
                                local_key=obs.key,
                                global_id=gid,
                                source_frame=obs.raw.get("frame_id", frame),
                                x_m=float(obs.xy[0]),
                                y_m=float(obs.xy[1]),
                                truth_id=obs.raw.get("truth_id", ""),
                                status="rejected",
                            )
                        )
                        continue
                else:
                    self.binding_strikes.pop(source_key, None)
                if not plausible or same_camera:
                    self.log(
                        frame,
                        "binding_rejected",
                        global_id=gid,
                        local_key=obs.key,
                        reason="camera_collision" if same_camera else "innovation_gate",
                    )
                    track = None
                    self.binding_strikes.pop(source_key, None)
            if track is None:
                if gid is not None or retired_binding:
                    obs.key = f"{source_key}~r{frame}"
                    self.routes[source_key] = obs.key
                track = self._birth(obs, frame, time_s)
            track.now.append(obs)
            track.occupied.add((obs.camera, frame))
            self.binding[obs.key] = track.gid

        # Match visible tracks from distinct cameras, plus newly changed Local IDs
        # to a coasting identity. Repeated evidence precedes any union.
        visible = [t for t in self.tracks.values() if t.now]
        coasting = [t for t in self.tracks.values() if not t.now]
        candidates = {}
        for i, a in enumerate(visible):
            for b in visible[i + 1 :] + coasting:
                if a.gid == b.gid or a.occupied & b.occupied:
                    continue
                cross = {o.camera for o in a.now} != {o.camera for o in b.now}
                historic_cameras = {cam for cam, _ in b.occupied}
                cameras_a = {o.camera for o in a.now}
                cross = bool(cameras_a - historic_cameras) if not b.now else cross
                if cross and not cfg.cross_allowed():
                    if np.linalg.norm(a.filter.x[:2] - b.filter.x[:2]) <= cfg.absolute_gate_m:
                        self.log(
                            frame,
                            "sync_blocked",
                            a=a.gid,
                            b=b.gid,
                            reason="unverified_time",
                            sync_status=cfg.sync_status,
                        )
                    continue
                if not b.now and (time_s - a.first > 0.8 or time_s - b.last > cfg.max_age_s):
                    continue
                # Current positions are observed measurements, not stale pre-update
                # filter positions, when both sides have observations this frame.
                axy = np.mean([o.xy for o in a.now], axis=0)
                bxy = np.mean([o.xy for o in b.now], axis=0) if b.now else b.filter.x[:2]
                score = self._distance(a, b, axy - bxy)
                if score is not None:
                    candidates[tuple(sorted((a.gid, b.gid)))] = score
        # Hungarian assignment per camera pair; candidate alternatives are checked
        # before assignment, so global optimization cannot hide local ambiguity.
        accepted_pairs = set()
        camera_sets = defaultdict(list)
        for pair, score in candidates.items():
            a, b = (self.tracks[g] for g in pair)
            ca = min(o.camera for o in a.now) if a.now else "coast"
            cb = min(o.camera for o in b.now) if b.now else "coast"
            camera_sets[tuple(sorted((ca, cb)))].append((pair, score))
        for _, entries in camera_sets.items():
            left = sorted({p[0] for p, _ in entries})
            right = sorted({p[1] for p, _ in entries})
            matrix = np.full((len(left), len(right)), 1e6)
            for pair, score in entries:
                matrix[left.index(pair[0]), right.index(pair[1])] = score[0]
            for i, j in zip(*linear_sum_assignment(matrix), strict=True):
                pair = left[i], right[j]
                if pair not in candidates:
                    continue
                score = candidates[pair]
                alternatives = []
                for other_pair, other_score in candidates.items():
                    shared = set(other_pair) & set(pair)
                    if other_pair == pair or len(shared) != 1:
                        continue
                    common = next(iter(shared))
                    first = next(g for g in pair if g != common)
                    second = next(g for g in other_pair if g != common)
                    # Two alternatives compete only when they cannot both be
                    # the same identity: an overlap in one camera is hard evidence.
                    # Complementary views of a newly changed ID are not rivals.
                    if self.tracks[first].occupied & self.tracks[second].occupied:
                        alternatives.append(other_score[0])
                margin = min(alternatives, default=1e6) - score[0]
                if margin < cfg.margin:
                    self.log(
                        frame,
                        "ambiguous",
                        a=pair[0],
                        b=pair[1],
                        cost=score[0],
                        margin=margin,
                        reason="close_alternative",
                    )
                    continue
                accepted_pairs.add(pair)
        for pair in list(self.evidence):
            if pair not in accepted_pairs:
                del self.evidence[pair]
        for pair in sorted(accepted_pairs, key=lambda p: candidates[p][0]):
            a_id, b_id = (self.root(g) for g in pair)
            if a_id == b_id:
                continue
            a, b = self.tracks.get(a_id), self.tracks.get(b_id)
            if a is None or b is None or a.occupied & b.occupied:
                continue
            first, hits = self.evidence.get(pair, (time_s, 0))
            hits += 1
            self.evidence[pair] = first, hits
            self.log(
                frame,
                "candidate",
                a=a_id,
                b=b_id,
                hits=hits,
                cost=candidates[pair][0],
                distance_m=candidates[pair][1],
                nis=candidates[pair][2],
            )
            if hits < cfg.alias_hits or time_s - first + 1e-8 < cfg.alias_span_s:
                continue
            keep, remove = sorted((a, b), key=lambda t: (t.first, t.gid))
            # The older track remains the persistent identity. Both measurement
            # sets are fused once below; its filter is not updated twice.
            self.parent[remove.gid] = keep.gid
            keep.aliases |= remove.aliases
            keep.occupied |= remove.occupied
            keep.now.extend(remove.now)
            keep.hits = max(keep.hits, remove.hits)
            for key in remove.aliases:
                self.binding[key] = keep.gid
            del self.tracks[remove.gid]
            self.log(
                frame,
                "merge",
                global_id=keep.gid,
                previous_id=remove.gid,
                evidence_hits=hits,
                sync_status=cfg.sync_status,
                provisional=int(cfg.sync_status != "verified"),
            )

        result = []
        for track in self.tracks.values():
            if not track.now:
                continue
            assert len({o.camera for o in track.now}) == len(track.now)
            measurements = [(o.xy, o.R) for o in track.now]
            eligible = [o for o in track.now if o.raw.get("display_eligible", True)]
            selected = min(eligible or track.now, key=lambda o: (np.trace(o.R), -o.confidence))
            xy, R = intersection(measurements) if cfg.fuse else (selected.xy, selected.R)
            track.filter.update(xy, R)
            track.hits += 1
            track.last = time_s
            track.history.append((time_s, xy.copy()))
            for name in ("embedding", "hsv"):
                values = [getattr(o, name) for o in track.now if getattr(o, name) is not None]
                if values:
                    value = np.mean(values, axis=0)
                    old = getattr(track, name)
                    value = value if old is None else 0.8 * old + 0.2 * value
                    norm = np.linalg.norm(value) if name == "embedding" else value.sum()
                    setattr(track, name, value / max(norm, 1e-12))
            confirmed = (
                track.hits >= cfg.confirm_hits and time_s - track.first + 1e-8 >= cfg.confirm_span_s
            )
            row = dict(
                frame=frame,
                timestamp=time_s,
                global_id=track.gid,
                x_raw=float(xy[0]),
                y_raw=float(xy[1]),
                x_m=float(track.filter.x[0]),
                y_m=float(track.filter.x[1]),
                vx_mps=float(track.filter.x[2]),
                vy_mps=float(track.filter.x[3]),
                speed_mps=float(np.linalg.norm(track.filter.x[2:])),
                position_uncertainty=float(np.sqrt(np.linalg.eigvalsh(R).max())),
                covariance_xx=float(R[0, 0]),
                covariance_xy=float(R[0, 1]),
                covariance_yy=float(R[1, 1]),
                status="measured" if confirmed else "tentative",
                observed=1,
                is_interpolated=0,
                is_outlier=0,
                segment=0,
                camera=selected.camera,
                local_key=selected.key,
                confidence=selected.confidence,
                match_confidence=0.0,
                team="Unknown",
                source_timestamp=selected.raw.get("timestamp", selected.t),
                source_keys="|".join(o.key for o in track.now),
                source_cameras="|".join(o.camera for o in track.now),
                sync_status=cfg.sync_status,
                fusion="covariance_intersection" if cfg.fuse else "best",
            )
            if eligible:
                self.outputs.append(row)
                result.append(row)
            else:
                self.log(
                    frame,
                    "ownership_excluded",
                    global_id=track.gid,
                    reason="same_roi_policy_as_baseline",
                    source_keys=row["source_keys"],
                )
            for obs in track.now:
                assignment = dict(
                    frame=frame,
                    time_s=time_s,
                    camera=obs.camera,
                    local_key=obs.key,
                    global_id=track.gid,
                    source_frame=obs.raw.get("frame_id", frame),
                    x_m=float(obs.xy[0]),
                    y_m=float(obs.xy[1]),
                    truth_id=obs.raw.get("truth_id", ""),
                )
                self.assignments.append(assignment)
        return result

    def finalize(self):
        # Resolve confirmed unions retrospectively, retaining every source assignment
        # and logging the time at which the union became supported.
        output = defaultdict(list)
        for row in self.outputs:
            row = dict(row, global_id=self.root(row["global_id"]))
            output[row["frame"], row["global_id"]].append(row)
        final = []
        for _, group in sorted(output.items()):
            row = min(group, key=lambda r: (r["position_uncertainty"], r["local_key"]))
            row["source_keys"] = "|".join(
                sorted({k for r in group for k in r["source_keys"].split("|")})
            )
            row["source_cameras"] = "|".join(
                sorted({k for r in group for k in r["source_cameras"].split("|")})
            )
            final.append(row)
        for row in self.assignments:
            row["global_id"] = self.root(row["global_id"])
        mapping = {key: self.root(gid) for key, gid in self.binding.items()}
        return final, mapping, self.assignments, self.logs
