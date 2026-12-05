"""Deterministic normalized quick shift: motion patterns, never social groups.

Inspired by stijnh/scalable-crowd-analysis (MIT), independently implemented.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def quick_shift(features, position_m, velocity_mps, radius=1.0):
    x = np.asarray(features, float).reshape(-1, 4)
    if not len(x):
        return []
    if not np.isfinite(x).all() or min(position_m, velocity_mps, radius) <= 0:
        raise ValueError("Finite features and positive scales are required")
    dp = np.linalg.norm(x[:, None, :2] - x[None, :, :2], axis=2) / position_m
    dv = np.linalg.norm(x[:, None, 2:] - x[None, :, 2:], axis=2) / velocity_mps
    distance = np.maximum(dp, dv)
    # Count density retains stationary patterns; deterministic index resolves equal modes.
    rho = np.exp(-(distance**2) / 2).sum(axis=1)
    order = sorted(range(len(x)), key=lambda i: (-rho[i], i))
    parent = list(range(len(x)))
    for rank, i in enumerate(order):
        earlier = order[:rank]
        if earlier:
            j = min(earlier, key=lambda j: (distance[i, j], j))
            if distance[i, j] <= radius:
                parent[i] = j
    for i in range(len(x)):
        root = i
        while parent[root] != root:
            root = parent[root]
        parent[i] = root
    return [[i for i, root in enumerate(parent) if root == r] for r in sorted(set(parent))]


class MotionPatterns:
    def __init__(self, cfg):
        self.cfg = cfg
        self.previous = {}
        self.next_id = 1
        self.since = {}
        self.motion_history = {}

    def update(self, t, features, sync_verified):
        keys = sorted(k for k, f in features.items() if f["valid"] and f["vx_mps"] is not None)
        # Unsynchronized cameras cannot establish a joint motion pattern.
        buckets = {}
        for k in keys:
            camera = "shared" if sync_verified else features[k]["camera"]
            buckets.setdefault(camera, []).append(k)
        groups = []
        for camera_keys in buckets.values():
            vectors = [
                [features[k][v] for v in ("x_m", "y_m", "vx_mps", "vy_mps")] for k in camera_keys
            ]
            labels = quick_shift(
                vectors,
                self.cfg["pattern_position_m"],
                self.cfg["pattern_velocity_mps"],
                self.cfg["pattern_radius"],
            )
            groups.extend(
                frozenset(features[camera_keys[i]]["segment_key"] for i in indices)
                for indices in labels
            )
        previous = {
            n: (members, last)
            for n, (members, last) in self.previous.items()
            if t - last <= self.cfg["pattern_cohesion_s"]
        }
        names = list(previous)
        scores = np.array(
            [[len(previous[n][0] & g) / len(previous[n][0] | g) for g in groups] for n in names]
        )
        links = {}
        if scores.size:
            ii, jj = linear_sum_assignment(scores, maximize=True)
            links = {int(j): names[i] for i, j in zip(ii, jj, strict=True) if scores[i, j] >= 0.5}
        output, current = {}, {}
        signatures = {}
        for key in keys:
            f = features[key]
            member = f["segment_key"]
            velocity = np.array([f["vx_mps"], f["vy_mps"]])
            old = self.motion_history.get(member)
            stable_since = t
            if (
                old
                and t - old[0] <= self.cfg["pattern_cohesion_s"]
                and np.linalg.norm(velocity - old[1]) <= self.cfg["pattern_velocity_mps"]
            ):
                stable_since = old[2]
            signatures[member] = (t, velocity, stable_since)
        for j, members in enumerate(groups):
            name = links.get(j)
            if name is None:
                name = f"motion-{self.next_id:04d}"
                self.next_id += 1
                self.since[name] = t
            current[name] = (members, t)
            for member in members:
                # Temporal cohesion follows the same tracklet across mode changes.
                output[member] = (name, t - signatures[member][2])
        self.previous = current
        self.since = {n: self.since[n] for n in current}
        self.motion_history = signatures
        return output
