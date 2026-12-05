"""Observed-cell occupancy; no hull filling, invented track or court geometry."""

import math
from collections import Counter, defaultdict
from itertools import combinations

import cv2
import numpy as np

from stadium_background import StadiumBackground

COLORS = {
    "soccer": (225, 110, 35),
    "running": (30, 145, 245),
    "walking": (65, 180, 65),
    "other_group": (180, 70, 160),
    "individual_dwell": (140, 140, 140),
    "unknown": (175, 185, 190),
}


def shapes(xy):
    points = np.array(xy, np.float32).reshape(-1, 2)
    hull = float(cv2.contourArea(cv2.convexHull(points))) if len(points) >= 3 else 0.0
    ellipse = None
    if len(points) >= 3:
        centered = points - points.mean(axis=0)
        values, vectors = np.linalg.eigh(centered.T @ centered / len(points))
        if values[0] > 1e-8:
            radii = np.sqrt(values)
            q = float(np.quantile(np.linalg.norm(centered @ vectors / radii, axis=1), 0.9))
            ellipse = float(math.pi * np.prod(radii) * q * q)
    return hull, ellipse


def occupancy(result, cfg, data, zones, contains):
    by_frame = defaultdict(list)
    for row in result["people"]:
        by_frame[row["frame"]].append(row)
    person_s, occupied_s, zone_time, zone_occupied = Counter(), Counter(), Counter(), Counter()
    overlaps, exchange_rows, previous, started = Counter(), [], {}, {}
    size = cfg["grid_m"]
    for tick in result["timeline"]:
        rows = by_frame[tick["frame"]]
        dt = tick["sample_s"]
        current = defaultdict(set)
        zone_seen = set()
        for row in rows:
            if not row["valid"]:
                continue
            x, y = math.floor(row["x_m"] / size), math.floor(row["y_m"] / size)
            key = (row["activity"], x, y)
            person_s[key] += dt
            current[(x, y)].add(row["activity"])
            for name, zone in zones.items():
                if zone["available"] and contains(zone, (row["x_m"], row["y_m"])):
                    zone_time[name] += dt
                    zone_seen.add(name)
        for name in zone_seen:
            zone_occupied[name] += dt
        for (x, y), activities in current.items():
            for a in activities:
                occupied_s[a, x, y] += dt
            for a, b in combinations(sorted(activities), 2):
                overlaps[a, b] += dt * size * size
        current_groups = defaultdict(set)
        for row in rows:
            if row["cluster_id"]:
                current_groups[row["cluster_id"]].add(row["segment_key"])
        for name, members in current_groups.items():
            prior = previous.get(name)
            started.setdefault(name, tick["time_s"])
            exchange_rows.append(
                dict(
                    frame=tick["frame"],
                    cluster_id=name,
                    duration_s=tick["time_s"] - started[name] + dt,
                    member_exchange_fraction=1 - len(members & prior) / len(members | prior)
                    if prior
                    else None,
                )
            )
        previous = dict(current_groups)
    grid = [
        dict(
            activity=a,
            x_min_m=x * size,
            y_min_m=y * size,
            cell_size_m=size,
            person_s=v,
            occupied_s=occupied_s[a, x, y],
            mean_density_ids_m2=(v / occupied_s[a, x, y] / size**2) if occupied_s[a, x, y] else 0,
        )
        for (a, x, y), v in sorted(person_s.items())
        if v > 0
    ]
    region = [
        dict(
            zone=name,
            available=z["available"],
            person_s=zone_time[name] if z["available"] else None,
            occupied_s=zone_occupied[name] if z["available"] else None,
            reason=z["source"],
        )
        for name, z in zones.items()
    ]
    overlap = [
        dict(activity_a=a, activity_b=b, same_cell_area_time_m2_s=value)
        for (a, b), value in sorted(overlaps.items())
    ]
    return grid, region, overlap, exchange_rows


class Renderer:
    def __init__(self, data, zones, background="stadium", layout_path=None):
        self.stadium = None
        if background == "stadium":
            self.stadium = StadiumBackground(data.get("calibration", {}), layout_path)
            self.width, self.height = self.stadium.width, self.stadium.height
            self.scale = self.stadium.scale
            self.zones = zones
            return
        if background != "plain":
            raise ValueError(f"Unknown map background: {background}")
        polygons = [z["contour"] for z in zones.values() if z["available"]]
        points = np.concatenate(polygons) if polygons else np.array([[0, 0], [100, 68]])
        self.lo, self.hi = points.min(axis=0) - 3, points.max(axis=0) + 3
        self.scale = min(900 / (self.hi[0] - self.lo[0]), 620 / (self.hi[1] - self.lo[1]))
        self.width, self.height = 1080, 820
        self.zones = zones

    def point(self, xy):
        if self.stadium is not None:
            return self.stadium.point(xy)
        x, y = (np.array(xy) - self.lo) * self.scale
        return int(35 + x), int(90 + y)

    def canvas(self, title):
        image = (
            self.stadium.image.copy()
            if self.stadium is not None
            else np.full((self.height, self.width, 3), (37, 43, 39), np.uint8)
        )
        cv2.putText(
            image, title, (25, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 1, cv2.LINE_AA
        )
        unavailable = ", ".join(k for k, z in self.zones.items() if not z["available"])
        cv2.putText(
            image,
            "Activity usage unverified in this run: " + unavailable,
            (25, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        if self.stadium is not None:
            cv2.putText(
                image,
                "Saved stadium layout | track and both courts retained "
                "| approximate facility outlines",
                (25, 88),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (180, 190, 180),
                1,
                cv2.LINE_AA,
            )
        for zone in self.zones.values():
            if zone["available"]:
                if self.stadium is not None and zone.get("kind") == "pitch":
                    continue
                pts = np.array([self.point(p) for p in zone["contour"]])
                cv2.polylines(image, [pts], True, (100, 120, 100), 1)
        for i, (a, color) in enumerate(COLORS.items()):
            x = 25 + (i % 3) * (self.width // 3)
            y = self.height - 72 + (i // 3) * 27
            cv2.rectangle(image, (x, y - 11), (x + 18, y + 3), color, -1)
            cv2.putText(image, a, (x + 26, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
        return image

    def render_grid(self, grid, title, heat=False):
        image = self.canvas(title)
        buckets = defaultdict(list)
        for row in grid:
            buckets[row["x_min_m"], row["y_min_m"], row["cell_size_m"]].append(row)
        maxima = max((sum(r["person_s"] for r in rows) for rows in buckets.values()), default=1)
        for rows in buckets.values():
            row = rows[0]
            p = self.point((row["x_min_m"], row["y_min_m"]))
            q = self.point(
                (row["x_min_m"] + row["cell_size_m"], row["y_min_m"] + row["cell_size_m"])
            )
            if heat:
                ratio = math.sqrt(sum(r["person_s"] for r in rows) / maxima)
                color = (int(60 * (1 - ratio)), int(210 * ratio), int(250 * ratio))
                cv2.rectangle(image, p, q, color, -1)
            else:
                # Split the cell outline so later activities cannot hide earlier ones.
                for i, value in enumerate(rows):
                    x1 = p[0] + round((q[0] - p[0]) * i / len(rows))
                    x2 = p[0] + round((q[0] - p[0]) * (i + 1) / len(rows))
                    cv2.rectangle(image, (x1, p[1]), (x2, q[1]), COLORS[value["activity"]], 1)
        return image

    def video(self, result, path, data, size):
        rows = defaultdict(list)
        for r in result["people"]:
            rows[r["frame"]].append(r)
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), data["fps"], (self.width, self.height)
        )
        if not writer.isOpened():
            raise RuntimeError("Video encoder could not be opened")
        try:
            for tick in result["timeline"]:
                image = self.canvas(
                    f"Activity top view | t={tick['time_s']:.2f}s "
                    f"| observed IDs={tick['observed_ids']}"
                )
                for r in rows[tick["frame"]]:
                    p = self.point((r["x_m"], r["y_m"]))
                    color = COLORS[r["activity"]]
                    if r["valid"]:
                        cell = np.floor([r["x_m"] / size, r["y_m"] / size]) * size
                        cv2.rectangle(image, self.point(cell), self.point(cell + size), color, 1)
                    cv2.circle(image, p, 4, color, -1 if r["valid"] else 1)
                    cv2.putText(
                        image,
                        str(r["global_id"]),
                        (p[0] + 5, p[1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.32,
                        color,
                        1,
                    )
                writer.write(image)
        finally:
            writer.release()


def save_image(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Image encoding failed")
    encoded.tofile(path)
