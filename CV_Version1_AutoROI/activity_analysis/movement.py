"""Causal movement features; PedPy finite differences and crowd LS tracklets.

Independent implementation. See source_manifest.json and licenses/.
Missing intervals and source segment changes are never bridged.
"""

import math
from collections import defaultdict, deque

import numpy as np


def validate_settings(cfg):
    for key, value in cfg.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
        if (
            key.endswith("fraction") or key in ("min_straightness", "ball_min_confidence")
        ) and value > 1:
            raise ValueError(f"{key} exceeds 1")
    if not cfg["stop_mps"] < cfg["run_mps"] < cfg["max_speed_mps"]:
        raise ValueError("Require stop < run < max speed")
    if cfg["min_activity_s"] > cfg["activity_window_s"]:
        raise ValueError("Activity history must fit the window")
    if cfg["ball_hold_s"] > cfg["ball_transfer_gap_s"]:
        raise ValueError("Ball hold must fit the transfer window")
    for name in ("soccer_min_transfers", "soccer_min_owners"):
        if cfg[name] < 2 or int(cfg[name]) != cfg[name]:
            raise ValueError(f"{name} must be an integer of at least two")


def fit_velocity(times, points):
    """LS fit in seconds and metres; also returns residual RMS in metres."""
    t = np.asarray(times, float)
    xy = np.asarray(points, float)
    if len(t) < 2 or np.ptp(t) <= 0:
        return None, None
    a = np.column_stack((np.ones(len(t)), t - t[-1]))
    coef = np.linalg.lstsq(a, xy, rcond=None)[0]
    residual = float(np.sqrt(np.mean(np.sum((a @ coef - xy) ** 2, axis=1))))
    return coef[1], residual


def interval_velocity(times, points):
    """PedPy-style displacement / actual elapsed time, one-sided causal border."""
    if len(times) < 2 or times[-1] <= times[0]:
        return None
    return (np.asarray(points[-1]) - points[0]) / (times[-1] - times[0])


class Movement:
    def __init__(self, cfg, sync_verified=True):
        self.cfg = cfg
        self.sync_verified = sync_verified
        self.history = defaultdict(deque)
        self.previous = {}
        self.sections = defaultdict(int)
        self.distance = defaultdict(float)
        self.last_velocity = {}
        self.last_time = None

    def update(self, t, people, ambiguous_ids=frozenset()):
        if not math.isfinite(t) or (self.last_time is not None and t <= self.last_time):
            raise ValueError("Movement timestamps must strictly increase")
        self.last_time = t
        output = {}
        for o in people:
            key = (o.global_id, o.segment)
            cfg = self.cfg
            prev = self.previous.get(key)
            valid = all(math.isfinite(v) for v in o.xy)
            reason = "measured" if valid else "nonfinite_position"
            if o.global_id in ambiguous_ids:
                valid, reason = False, "unresolved_source_identity"
            if o.uncertainty_m is not None and o.uncertainty_m > cfg["max_uncertainty_m"]:
                valid, reason = False, "position_uncertainty"
            if np.linalg.norm(np.subtract(o.xy, o.raw_xy)) > cfg["max_raw_correction_m"]:
                valid, reason = False, "large_filter_correction"
            gap = t - prev[0] if prev else None
            displacement = float(np.linalg.norm(np.subtract(o.xy, prev[1]))) if prev else 0.0
            split = prev is not None and (
                (not self.sync_verified and o.camera != prev[2])
                or gap > cfg["max_gap_s"] + 1e-8
                or displacement > cfg["max_speed_mps"] * gap + cfg["jump_margin_m"]
            )
            if split or not valid:
                self.history[key].clear()
                self.sections[key] += 1
                self.distance[key] = 0.0
                self.last_velocity.pop(key, None)
            if split:
                reason = "gap_or_identity_discontinuity"
            if not valid:
                self.previous.pop(key, None)
            else:
                if prev and not split:
                    self.distance[key] += displacement
                self.previous[key] = (t, o.xy, o.camera)
                self.history[key].append((t, o.xy))
            hist = self.history[key]
            while hist and t - hist[0][0] > cfg["activity_window_s"] + 1e-8:
                hist.popleft()
            short = [(s, p) for s, p in hist if t - s <= cfg["velocity_window_s"] + 1e-8]
            velocity, residual = fit_velocity([s for s, _ in short], [p for _, p in short])
            finite = interval_velocity([s for s, _ in short], [p for _, p in short])
            speed = float(np.linalg.norm(velocity)) if velocity is not None else None
            acceleration = speed_delta = turn = None
            if velocity is not None:
                prior = self.last_velocity.get(key)
                if prior and t > prior[0]:
                    acceleration = float(np.linalg.norm(velocity - prior[1]) / (t - prior[0]))
                    speed_delta = speed - float(np.linalg.norm(prior[1]))
                    if speed >= cfg["stop_mps"] and np.linalg.norm(prior[1]) >= cfg["stop_mps"]:
                        a, b = (
                            math.atan2(velocity[1], velocity[0]),
                            math.atan2(prior[1][1], prior[1][0]),
                        )
                        turn = abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b))))
                self.last_velocity[key] = (t, velocity)
            # Non-overlapping elapsed intervals give time-weighted long-window statistics.
            bins = []
            if hist:
                anchor_t, anchor_p = hist[0]
                for s, p in hist:
                    if s - anchor_t >= cfg["velocity_window_s"] - 1e-8:
                        dt = s - anchor_t
                        bins.append((dt, float(np.linalg.norm(np.subtract(p, anchor_p))) / dt))
                        anchor_t, anchor_p = s, p
            duration = sum(dt for dt, _ in bins)
            mean = sum(dt * v for dt, v in bins) / duration if duration else None
            variance = sum(dt * (v - mean) ** 2 for dt, v in bins) / duration if duration else None
            stop_s = sum(dt for dt, v in bins if v < cfg["stop_mps"])
            run_s = sum(dt for dt, v in bins if v >= cfg["run_mps"])
            walk_s = duration - stop_s - run_s
            points = [p for _, p in hist]
            path = sum(
                float(np.linalg.norm(np.subtract(b, a)))
                for a, b in zip(points, points[1:], strict=False)
            )
            straight = (
                float(np.linalg.norm(np.subtract(points[-1], points[0]))) / path if path else 0.0
            )
            action_points = [(s, p) for s, p in hist if t - s <= cfg["action_window_s"] + 1e-8]
            action_velocity, _ = fit_velocity(
                [s for s, _ in action_points], [p for _, p in action_points]
            )
            action_speed = (
                float(np.linalg.norm(action_velocity)) if action_velocity is not None else None
            )
            action = (
                "unknown"
                if action_speed is None
                else "stationary"
                if action_speed < cfg["stop_mps"]
                else ("running" if action_speed >= cfg["run_mps"] else "walking")
            )
            if not valid:
                action = "unknown"
            output[key] = dict(
                global_id=o.global_id,
                source_segment=o.segment,
                continuous_segment=self.sections[key],
                segment_key=f"{o.global_id}:{o.segment}:{self.sections[key]}",
                x_m=float(o.xy[0]),
                y_m=float(o.xy[1]),
                camera=o.camera,
                valid=valid,
                quality_reason=reason,
                history_s=duration,
                vx_mps=float(velocity[0]) if velocity is not None else None,
                vy_mps=float(velocity[1]) if velocity is not None else None,
                speed_mps=speed,
                interval_speed_mps=float(np.linalg.norm(finite)) if finite is not None else None,
                direction_deg=math.degrees(math.atan2(velocity[1], velocity[0]))
                if speed and speed >= cfg["stop_mps"]
                else None,
                acceleration_mps2=acceleration,
                speed_change_mps=speed_delta,
                direction_change_deg=turn,
                distance_m=self.distance[key],
                residual_m=residual,
                action=action,
                stop_s=stop_s,
                stop_fraction=stop_s / duration if duration else None,
                run_fraction=run_s / duration if duration else None,
                walk_fraction=walk_s / duration if duration else None,
                mean_speed_mps=mean,
                speed_cv=math.sqrt(variance) / mean if mean and variance is not None else None,
                straightness=straight,
            )
        # Bound memory; a returning ID after expiry starts a new continuous section.
        for key in list(self.previous):
            if t - self.previous[key][0] > self.cfg["activity_window_s"]:
                self.previous.pop(key)
                self.history.pop(key, None)
                self.last_velocity.pop(key, None)
                self.sections[key] += 1
                self.distance[key] = 0.0
        return output
