"""Render the team's saved stadium layout without treating it as surveyed usage zones."""

import json
import math
from pathlib import Path

import cv2
import numpy as np


def capsule(track, radii):
    left, right = track["straight_centers_x_m"]
    cy = track["center_y_m"]
    rx, ry = radii
    angles = np.linspace(-math.pi / 2, math.pi / 2, 81)
    return np.vstack(
        (
            np.column_stack((right + rx * np.cos(angles), cy + ry * np.sin(angles))),
            np.column_stack((left - rx * np.cos(angles), cy - ry * np.sin(angles))),
        )
    )


class StadiumBackground:
    width, height = 1440, 1040

    def __init__(self, calibration, path=None):
        self.layout_path = Path(path) if path else Path(__file__).with_name("stadium_layout.json")
        self.layout = json.loads(self.layout_path.read_text(encoding="utf-8-sig"))
        self.length, self.breadth = calibration.get("soccer_dimensions_m", (100, 68))
        outer = capsule(self.layout["track"], self.layout["track"]["outer_radii_m"])
        self.lo, self.hi = outer.min(axis=0) - 4, outer.max(axis=0) + 4
        self.scale = min(1376 / (self.hi[0] - self.lo[0]), 730 / (self.hi[1] - self.lo[1]))
        extent = (self.hi - self.lo) * self.scale
        self.offset = np.array([(self.width - extent[0]) / 2, 150.0])
        self.image = self.draw(calibration.get("field_dimensions", {}))

    def point(self, xy):
        return tuple(np.rint((np.array(xy) - self.lo) * self.scale + self.offset).astype(int))

    def polygon(self, points):
        return np.array([self.point(p) for p in points], np.int32)

    def rectangle(self, image, a, b, color, thickness=1):
        cv2.rectangle(image, self.point(a), self.point(b), color, thickness, cv2.LINE_AA)

    def draw(self, dimensions):
        image = np.full((self.height, self.width, 3), (31, 36, 31), np.uint8)
        track = self.layout["track"]
        inside, outside = np.array(track["inner_radii_m"]), np.array(track["outer_radii_m"])
        cv2.fillPoly(image, [self.polygon(capsule(track, outside))], (122, 157, 180))
        cv2.fillPoly(image, [self.polygon(capsule(track, inside))], (64, 91, 68))
        for i in range(track["lanes"] + 1):
            radii = inside + (outside - inside) * i / track["lanes"]
            cv2.polylines(
                image, [self.polygon(capsule(track, radii))], True, (213, 224, 224), 1, cv2.LINE_AA
            )
        length, width = self.length, self.breadth
        for i in range(10):
            self.rectangle(
                image,
                (i * length / 10, 0),
                ((i + 1) * length / 10, width),
                (65, 112 if i % 2 else 120, 71),
                -1,
            )
        white = (227, 240, 229)
        self.rectangle(image, (0, 0), (length, width), white, 2)
        cv2.line(image, self.point((length / 2, 0)), self.point((length / 2, width)), white, 2)
        radius = dimensions.get("center_circle_radius", 9.15)
        cv2.circle(image, self.point((length / 2, width / 2)), round(radius * self.scale), white, 2)
        cv2.circle(image, self.point((length / 2, width / 2)), 3, white, -1)
        for left in (True, False):
            for depth, across in (
                (dimensions.get("penalty_depth", 16.5), dimensions.get("penalty_width", 40.32)),
                (dimensions.get("goal_depth", 5.5), dimensions.get("goal_width", 18.32)),
            ):
                x1, x2 = (0, depth) if left else (length - depth, length)
                self.rectangle(
                    image, (x1, (width - across) / 2), (x2, (width + across) / 2), white, 2
                )
            x = dimensions.get("penalty_mark_distance", 11)
            cv2.circle(image, self.point((x if left else length - x, width / 2)), 3, white, -1)
        for i, (x1, x2, y1, y2) in enumerate(self.layout["basketball"], start=1):
            self.rectangle(image, (x1, y1), (x2, y2), (131, 157, 179), -1)
            self.rectangle(image, (x1, y1), (x2, y2), white)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            cv2.line(image, self.point((x1, cy)), self.point((x2, cy)), white, 1)
            cv2.circle(image, self.point((cx, cy)), round(1.8 * self.scale), white, 1)
            for y, direction in ((y1, 1), (y2, -1)):
                self.rectangle(image, (cx - 2.45, y), (cx + 2.45, y + direction * 5.8), white)
            label = self.point((cx, y1 - 2))
            cv2.putText(
                image,
                f"COURT {i}",
                (label[0] - 38, label[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (225, 229, 218),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            image,
            "RUNNING TRACK",
            self.point((34, -8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (248, 248, 241),
            1,
            cv2.LINE_AA,
        )
        return image
