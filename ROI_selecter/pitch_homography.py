"""Calibrate original-video pixels to a 105 x 68 m pitch and map detection CSVs.

Run from the project root: python ROI_selecter/pitch_homography.py
Only OpenCV and NumPy are needed; no detector/model is run by this script.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORNER_NAMES = ("far-left", "far-right", "near-right", "near-left")
BOUNDARY_NAMES = ("far goal line", "right touchline", "near goal line", "left touchline")
METER_COLUMNS = ("x_meter", "y_meter", "in_pitch")
REGION_COLORS = {
    "football": (60, 245, 255),
    "track": (0, 165, 255),
    "basketball": (255, 160, 80),
}


def video_metadata(path):
    path = Path(path)
    cap = cv.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        size = [int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))]
        fps = float(cap.get(cv.CAP_PROP_FPS))
        frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if min(size) <= 0 or not math.isfinite(fps) or fps <= 0 or frames <= 0:
            raise ValueError(f"Invalid video metadata: {path}")
    finally:
        cap.release()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"name": path.name, "sha256": digest, "size": size, "fps": fps, "frames": frames}


def corners_from_boundary_lines(boundaries, video):
    """Intersect four observed lines; the resulting pitch corners may be off-screen.

    Each line needs at least two visible original-frame points, in the order
    far goal line, right touchline, near goal line, left touchline.
    """
    if len(boundaries) != 4:
        raise ValueError("Provide four boundary lines: far, right, near, left")
    lines = []
    for name, boundary in zip(BOUNDARY_NAMES, boundaries, strict=True):
        points = np.asarray(boundary, dtype=np.float64)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 2
            or not np.isfinite(points).all()
        ):
            raise ValueError(f"{name} needs at least two finite visible points")
        if ((points < 0) | (points >= video["size"])).any():
            raise ValueError(f"Choose visible original-frame points on the {name}")
        if np.max(np.linalg.norm(points - points[0], axis=1)) < 20:
            raise ValueError(f"Choose more widely separated points on the {name}")
        vx, vy, x, y = cv.fitLine(points.astype(np.float32), cv.DIST_L2, 0, 0.01, 0.01).ravel()
        lines.append(np.array([-vy, vx, vy * x - vx * y], dtype=float))
    corners = []
    for first, second in [(0, 3), (0, 1), (2, 1), (2, 3)]:
        point = np.cross(lines[first], lines[second])
        if abs(point[2]) < 1e-8:
            raise ValueError("Adjacent boundary lines are parallel; choose pitch boundary lines")
        corners.append(point[:2] / point[2])
    return np.asarray(corners)


class PitchCalibration:
    """x: far goal to near goal (105 m); y: left to right (68 m) in test2."""

    def __init__(self, corners, video, length=105.0, width=68.0, frame=0, boundary_lines=None):
        self.video = video
        self.length, self.width = float(length), float(width)
        self.frame = frame
        self.corners = np.asarray(corners, dtype=np.float64)
        self.boundary_lines = boundary_lines
        if not all(math.isfinite(n) and n > 0 for n in (self.length, self.width)):
            raise ValueError("Pitch dimensions must be finite positive numbers")
        if self.corners.shape != (4, 2) or not np.isfinite(self.corners).all():
            raise ValueError("Select exactly four finite original-frame (x, y) points")
        w, h = video["size"]
        if boundary_lines is not None:
            inferred = corners_from_boundary_lines(boundary_lines, video)
            if not np.allclose(self.corners, inferred, atol=1e-3):
                raise ValueError("Saved corners do not match the boundary-line intersections")
        elif ((self.corners < 0) | (self.corners >= [w, h])).any():
            raise ValueError("Corners must be inside the original video frame")
        if not isinstance(frame, int) or not 0 <= frame < video["frames"]:
            raise ValueError("Calibration frame is outside the video")
        contour = self.corners.astype(np.float32)
        if not cv.isContourConvex(contour) or cv.contourArea(contour, oriented=True) <= 100:
            raise ValueError("Use far-left, far-right, near-right, near-left; avoid crossed points")
        # In test2 the far/near edges are GOAL lines (width), not touchlines (length).
        # Rotate the plan so that its horizontal axis still follows the 105 m length.
        target = np.float32([[0, 0], [0, self.width], [self.length, self.width], [self.length, 0]])
        self.matrix = cv.getPerspectiveTransform(contour, target)
        if not np.isfinite(self.matrix).all() or np.linalg.matrix_rank(self.matrix) != 3:
            raise ValueError("Degenerate homography; select four separated pitch corners")
        projected = self.transform(self.corners)
        if not np.allclose(projected, target, atol=1e-3):
            raise ValueError("Unstable homography; select four separated pitch corners")

    @classmethod
    def from_boundary_lines(cls, boundaries, video, length=105.0, width=68.0, frame=0):
        return cls(
            corners_from_boundary_lines(boundaries, video),
            video,
            length,
            width,
            frame,
            boundary_lines=boundaries,
        )

    def transform(self, points):
        """Return NaN for projections at the horizon instead of OpenCV's false (0, 0)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        homogeneous = np.column_stack((points, np.ones(len(points)))) @ self.matrix.T
        result = np.full((len(points), 2), np.nan)
        valid = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 2]) > 1e-10)
        result[valid] = homogeneous[valid, :2] / homogeneous[valid, 2, None]
        return result

    def contains(self, x, y):
        tolerance = 1e-6
        return (
            math.isfinite(x)
            and math.isfinite(y)
            and -tolerance <= x <= self.length + tolerance
            and -tolerance <= y <= self.width + tolerance
        )

    def save(self, path):
        data = {
            "version": 1,
            "coordinate_system": "original_video_pixels",
            "video": self.video,
            "calibration_frame": self.frame,
            "corner_order": list(CORNER_NAMES),
            "corners_px": self.corners.tolist(),
            "pitch_length_m": self.length,
            "pitch_width_m": self.width,
            "origin": "far-left; +x toward near-left, +y toward far-right",
            "axis_order": "x_length_far_to_near_y_width_left_to_right",
            "homography": self.matrix.tolist(),
            "calibration_method": "boundary_lines"
            if self.boundary_lines is not None
            else "corners",
            "boundary_lines_px": self.boundary_lines,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path, video):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            data.get("version") != 1
            or data.get("coordinate_system") != "original_video_pixels"
            or data.get("corner_order") != list(CORNER_NAMES)
            or data.get("axis_order") != "x_length_far_to_near_y_width_left_to_right"
        ):
            raise ValueError("Unsupported calibration format or corner order")
        saved = data["video"]
        if saved["sha256"] != video["sha256"] or saved["size"] != video["size"]:
            raise ValueError("Calibration belongs to a different video; use --select-corners")
        # Recompute from the saved original-pixel points, never trust a stale matrix.
        return cls(
            data["corners_px"],
            video,
            data["pitch_length_m"],
            data["pitch_width_m"],
            data["calibration_frame"],
            boundary_lines=data.get("boundary_lines_px"),
        )


def select_corners(video_path, metadata, frame_index, length, width, use_lines=False):
    """Scale display only; store clicks in the original frame's pixel coordinates."""
    cap = cv.VideoCapture(str(video_path))
    try:
        cap.set(cv.CAP_PROP_POS_FRAMES, frame_index)
        ok, original = cap.read()
        if not ok:
            raise ValueError(f"Cannot read calibration frame {frame_index}")
    finally:
        cap.release()
    height, image_width = original.shape[:2]
    factor = min(1.0, 1280 / image_width, 720 / height)
    display_size = (round(image_width * factor), round(height * factor))
    sx, sy = display_size[0] / image_width, display_size[1] / height
    points = []
    title = "Pitch boundary lines" if use_lines else "Pitch corners | original video pixels"
    total_points = 8 if use_lines else 4
    point_names = (
        [f"{name}: point {number}" for name in BOUNDARY_NAMES for number in (1, 2)]
        if use_lines
        else CORNER_NAMES
    )
    message = ""

    def on_mouse(event, x, y, _flags, _param):
        if event == cv.EVENT_LBUTTONDOWN and len(points) < total_points:
            points.append([min(image_width - 1, x / sx), min(height - 1, y / sy)])
        elif event == cv.EVENT_RBUTTONDOWN and points:
            points.pop()

    try:
        # AUTOSIZE prevents a second OS/window resize from changing click coordinates.
        cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(title, on_mouse)
        while True:
            display = cv.resize(original, display_size)
            screen_points = np.rint(np.asarray(points).reshape(-1, 2) * [sx, sy]).astype(int)
            if use_lines:
                for index in range(0, len(screen_points) - 1, 2):
                    a, b = screen_points[index : index + 2]
                    direction = b - a
                    cv.line(
                        display,
                        tuple(map(int, a - 20 * direction)),
                        tuple(map(int, b + 20 * direction)),
                        (0, 255, 255),
                        2,
                    )
            elif len(points) > 1:
                cv.polylines(display, [screen_points], len(points) == 4, (0, 255, 255), 2)
            for index, (x, y) in enumerate(screen_points):
                cv.circle(display, (int(x), int(y)), 6, (0, 0, 255), -1)
                cv.putText(
                    display,
                    f"{index + 1} {point_names[index]}",
                    (int(x) + 8, int(y)),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2,
                )
            next_step = (
                f"Click {len(points) + 1}: {point_names[len(points)]}"
                if len(points) < total_points
                else (
                    "Boundary lines selected. S / Enter: save"
                    if use_lines
                    else "Four corners selected. S / Enter: save"
                )
            )
            cv.rectangle(display, (0, 0), (display_size[0], 76), (20, 20, 20), -1)
            for y, text in [
                (20, next_step),
                (43, "Z / right-click: undo | R: reset | Esc: cancel"),
                (66, message or f"Pitch: {length:g} x {width:g} m"),
            ]:
                cv.putText(display, text, (10, y), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv.imshow(title, display)
            key = cv.waitKey(30) & 0xFF
            if key == 27 or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                raise InterruptedError("Corner selection cancelled; calibration was not saved")
            if key in (ord("z"), ord("Z")) and points:
                points.pop()
                message = ""
            elif key in (ord("r"), ord("R")):
                points.clear()
                message = ""
            elif key in (ord("s"), ord("S"), 13) and len(points) == total_points:
                try:
                    if use_lines:
                        boundaries = [points[index : index + 2] for index in range(0, 8, 2)]
                        return PitchCalibration.from_boundary_lines(
                            boundaries, metadata, length, width, frame_index
                        )
                    return PitchCalibration(points, metadata, length, width, frame_index)
                except ValueError as error:
                    message = str(error)
    except cv.error as error:
        raise RuntimeError(
            "Corner selection needs desktop OpenCV. Install requirements-tracking.txt "
            "in a separate virtual environment (opencv-python, not headless)."
        ) from error
    finally:
        # headless OpenCV can also raise here, masking the useful error above.
        try:
            cv.destroyAllWindows()
        except cv.error:
            pass


def is_person(row):
    if row.get("class_id", "") != "":
        return row["class_id"] in ("0", "0.0")
    return row.get("class_name", "person") == "person"


def convert_csv(input_path, output_path, calibration):
    """Preserve all rows/columns; extrapolated people retain coordinates with in_pitch=0."""
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Use a separate output CSV to preserve the original detections")
    by_frame = defaultdict(list)
    row_count = converted = outside = 0
    max_frame = -1
    with input_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"frame", "foot_x", "foot_y"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV needs frame, foot_x, foot_y in original-video pixels")
        columns = list(reader.fieldnames)
        columns.extend(name for name in METER_COLUMNS if name not in columns)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        try:
            with temporary.open("w", newline="", encoding="utf-8-sig") as target:
                writer = csv.DictWriter(target, fieldnames=columns)
                writer.writeheader()
                for row in reader:
                    row_count += 1
                    frame = int(row["frame"])
                    if not 0 <= frame < calibration.video["frames"]:
                        raise ValueError(f"CSV row {row_count + 1}: frame outside the source video")
                    max_frame = max(max_frame, frame)
                    row.update(dict.fromkeys(METER_COLUMNS, ""))
                    if is_person(row) and row["foot_x"].strip() and row["foot_y"].strip():
                        foot = [float(row["foot_x"]), float(row["foot_y"])]
                        if not all(math.isfinite(value) for value in foot):
                            raise ValueError(
                                f"CSV row {row_count + 1}: non-finite foot coordinates"
                            )
                        x, y = calibration.transform([foot])[0]
                        if math.isfinite(x) and math.isfinite(y):
                            inside = calibration.contains(x, y)
                            row.update(x_meter=f"{x:.6f}", y_meter=f"{y:.6f}", in_pitch=int(inside))
                            by_frame[frame].append(
                                {
                                    "x": x,
                                    "y": y,
                                    "inside": inside,
                                    "track_id": row.get("track_id", ""),
                                    "region": row.get("region", "football"),
                                }
                            )
                            converted += 1
                            outside += not inside
                    writer.writerow(row)
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)
    return by_frame, {
        "rows": row_count,
        "converted_people": converted,
        "outside_pitch": outside,
        "last_detection_frame": max_frame,
    }


def load_ground_regions(path, calibration):
    """Project every original-pixel ROI with the same pitch homography."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    regions = {}
    reference = np.r_[calibration.corners.mean(axis=0), 1] @ calibration.matrix[2]
    for name, polygons in config.items():
        regions[name] = []
        for polygon in polygons:
            points = np.asarray(polygon, dtype=float)
            if (
                points.ndim != 2
                or points.shape[1] != 2
                or len(points) < 3
                or not np.isfinite(points).all()
            ):
                raise ValueError(f"Invalid ground ROI polygon: {name}")
            denominators = np.column_stack((points, np.ones(len(points)))) @ calibration.matrix[2]
            if not np.all(denominators * reference > 1e-10):
                raise ValueError(f"ROI {name} crosses the horizon; select only the ground plane")
            transformed = calibration.transform(points)
            if not np.isfinite(transformed).all():
                raise ValueError(f"ROI {name} cannot be projected to the ground plane")
            regions[name].append(transformed)
    return regions


def ground_bounds(calibration, people, margin=30.0):
    """Keep the pitch, surrounding ground, and ALL people in one fixed metric view.

    ROI vertices alone do not drive the view: points close to the image horizon can
    project hundreds of meters away and shrink the useful site to a tiny rectangle.
    Their outlines are clipped to this view, but no finite person position is hidden.
    """
    points = [[-margin, -margin], [calibration.length + margin, calibration.width + margin]]
    points.extend([person["x"], person["y"]] for person in people)
    points = np.asarray(points, dtype=float)
    minimum = np.floor((points.min(axis=0) - 3) / 10) * 10
    maximum = np.ceil((points.max(axis=0) + 3) / 10) * 10
    return tuple(map(float, [*minimum, *maximum]))


def draw_pitch(calibration, people, frame, fps, *, bounds=None, regions=None, pitch_only=False):
    """Draw all regions on a shared metric plane with equal pixels/meter on both axes."""
    if bounds is None:
        bounds = (
            (0, 0, calibration.length, calibration.width)
            if pitch_only
            else ground_bounds(calibration, people)
        )
    xmin, ymin, xmax, ymax = bounds
    left, top = 65, 105
    scale = min(9, 1150 / (xmax - xmin), 660 / (ymax - ymin))
    right, bottom = left + round((xmax - xmin) * scale), top + round((ymax - ymin) * scale)
    canvas = np.full((bottom + 65, right + 65, 3), (38, 38, 38), dtype=np.uint8)
    canvas[top : bottom + 1, left : right + 1] = (60, 60, 60)
    white = (230, 240, 230)

    def pixel(x, y):
        return round(left + (x - xmin) * scale), round(top + (y - ymin) * scale)

    def line(x1, y1, x2, y2):
        cv.line(canvas, pixel(x1, y1), pixel(x2, y2), white, 2, cv.LINE_AA)

    # Render in a viewport so extrapolated ROI edges cannot spill over the labels.
    viewport = canvas[top : bottom + 1, left : right + 1]
    for name, polygons in (regions or {}).items():
        color = REGION_COLORS.get(name, (200, 200, 200))
        overlay = viewport.copy()
        for polygon in polygons:
            local = np.rint((polygon - [xmin, ymin]) * scale).astype(np.int32)
            cv.fillPoly(overlay, [local], color)
        cv.addWeighted(overlay, 0.18, viewport, 0.82, 0, dst=viewport)
    # A football field is still the physical reference for all three regions.
    cv.rectangle(
        canvas, pixel(0, 0), pixel(calibration.length, calibration.width), (55, 115, 45), -1
    )
    for x in range(math.ceil(xmin / 10) * 10, math.floor(xmax) + 1, 10):
        cv.line(canvas, pixel(x, ymin), pixel(x, ymax), (90, 105, 90), 1)
        cv.putText(
            canvas,
            str(x),
            (pixel(x, ymin)[0] - 5, top - 10),
            cv.FONT_HERSHEY_SIMPLEX,
            0.4,
            white,
            1,
        )
    for y in range(math.ceil(ymin / 10) * 10, math.floor(ymax) + 1, 10):
        cv.line(canvas, pixel(xmin, y), pixel(xmax, y), (90, 105, 90), 1)
        cv.putText(
            canvas,
            str(y),
            (left - 35, pixel(xmin, y)[1] + 5),
            cv.FONT_HERSHEY_SIMPLEX,
            0.4,
            white,
            1,
        )
    for name, polygons in (regions or {}).items():
        color = REGION_COLORS.get(name, (200, 200, 200))
        for polygon in polygons:
            local = np.rint((polygon - [xmin, ymin]) * scale).astype(np.int32)
            cv.polylines(viewport, [local], True, color, 2, cv.LINE_AA)
    cv.rectangle(canvas, pixel(0, 0), pixel(calibration.length, calibration.width), white, 2)
    line(calibration.length / 2, 0, calibration.length / 2, calibration.width)
    cv.circle(
        canvas,
        pixel(calibration.length / 2, calibration.width / 2),
        round(9.15 * scale),
        white,
        2,
        cv.LINE_AA,
    )
    cv.circle(canvas, pixel(calibration.length / 2, calibration.width / 2), 3, white, -1)
    for goal_x, direction in [(0, 1), (calibration.length, -1)]:
        for depth, span in [(16.5, 40.32), (5.5, 18.32)]:
            low, high = (calibration.width - span) / 2, (calibration.width + span) / 2
            line(goal_x, low, goal_x + direction * depth, low)
            line(goal_x + direction * depth, low, goal_x + direction * depth, high)
            line(goal_x + direction * depth, high, goal_x, high)
        cv.circle(canvas, pixel(goal_x + direction * 11, calibration.width / 2), 3, white, -1)
    visible = [person for person in people if person["inside"]] if pitch_only else people
    for person in visible:
        point = pixel(person["x"], person["y"])
        color = REGION_COLORS.get(person["region"], (255, 255, 0))
        cv.circle(canvas, point, 6, (0, 0, 0), -1, cv.LINE_AA)
        cv.circle(canvas, point, 4, color, -1, cv.LINE_AA)
        if person["track_id"]:
            cv.putText(
                canvas,
                str(person["track_id"]),
                (point[0] + 6, point[1] - 5),
                cv.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv.LINE_AA,
            )
    caption = (
        f"Frame {frame} | {frame / fps:.2f}s | People: {len(visible)} | "
        f"In pitch: {sum(person['inside'] for person in people)}"
    )
    cv.putText(canvas, caption, (left, 28), cv.FONT_HERSHEY_SIMPLEX, 0.6, white, 1)
    legend_x = left
    for region, color in REGION_COLORS.items():
        count = sum(person["region"] == region for person in visible)
        cv.putText(
            canvas, f"{region}: {count}", (legend_x, 55), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
        )
        legend_x += 190
    cv.putText(
        canvas,
        "x (m): far -> near | y (m): left -> right | grid: 10 m",
        (left, bottom + 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.55,
        white,
        1,
    )
    return canvas


def analysis_frame_count(csv_path, metadata, last_frame):
    """Use a matching run summary to retain trailing frames with zero detections."""
    path = Path(csv_path).with_name("summary.json")
    if path.exists():
        summary = json.loads(path.read_text(encoding="utf-8"))
        count = summary.get("metrics", {}).get("frames")
        if (
            summary.get("original_size") == metadata["size"]
            and summary.get("source_fps") == metadata["fps"]
            and isinstance(count, int)
            and last_frame < count <= metadata["frames"]
        ):
            return count
    if last_frame < 0:
        raise ValueError("Empty CSV needs a matching summary.json or explicit --frame-count")
    print(
        "[INFO] No matching summary; map ends at last CSV frame. "
        "Use --frame-count to include later empty frames."
    )
    return last_frame + 1


def render_maps(
    calibration, by_frame, frame_count, video_path, image_path, *, regions=None, pitch_only=False
):
    fps = calibration.video["fps"]
    people = [person for items in by_frame.values() for person in items]
    bounds = (
        (0, 0, calibration.length, calibration.width)
        if pitch_only
        else ground_bounds(calibration, people)
    )
    options = {"bounds": bounds, "regions": regions, "pitch_only": pitch_only}
    sample = draw_pitch(calibration, [], 0, fps, **options)
    height, width = sample.shape[:2]
    video_path, image_path = Path(video_path), Path(image_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = video_path.with_name(video_path.stem + ".tmp.mp4")
    writer = cv.VideoWriter(
        str(temporary),
        cv.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width + width % 2, height + height % 2),
    )
    try:
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create map video: {video_path}")
        for frame in range(frame_count):
            image = draw_pitch(calibration, by_frame.get(frame, []), frame, fps, **options)
            writer.write(
                cv.copyMakeBorder(
                    image, 0, height % 2, 0, width % 2, cv.BORDER_CONSTANT, value=(38, 38, 38)
                )
            )
    except BaseException:
        writer.release()
        temporary.unlink(missing_ok=True)
        raise
    writer.release()
    temporary.replace(video_path)
    ok, encoded = cv.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Cannot encode pitch map: {image_path}")
    encoded.tofile(str(image_path))  # Unicode-safe on Windows.
    return bounds


def preview_video(path):
    title = "Top-down ground map | Space: pause | Esc: close | loops automatically"
    cap = cv.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open map preview: {path}")
        delay = max(1, round(1000 / cap.get(cv.CAP_PROP_FPS)))
        cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
        paused = False
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    cap.set(cv.CAP_PROP_POS_FRAMES, 0)
                    continue
                cv.imshow(title, frame)
            key = cv.waitKey(delay) & 0xFF
            if key == 27 or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
    finally:
        cap.release()
        cv.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=PROJECT_ROOT /"data"/ "test2.mp4")
    parser.add_argument(
        "--csv", type=Path, default=PROJECT_ROOT / "outputs/roi_analysis/detections.csv"
    )
    parser.add_argument("--calibration", type=Path, default=PROJECT_ROOT / "pitch_calibration.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/pitch_map")
    parser.add_argument(
        "--regions",
        type=Path,
        help="Original-pixel ROI JSON; uses roi_config.json for test2 by default",
    )
    parser.add_argument(
        "--pitch-only", action="store_true", help="Show only people inside the pitch"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--select-corners", action="store_true", help="Replace saved calibration"
    )
    selection.add_argument(
        "--select-lines",
        action="store_true",
        help="Infer off-screen corners from 2 visible points on each of 4 lines",
    )
    parser.add_argument(
        "--calibrate-only", action="store_true", help="Save/reuse corners; skip CSV"
    )
    parser.add_argument("--calibration-frame", type=int, default=0)
    parser.add_argument("--length", type=float, default=105.0, help="Used for NEW calibration only")
    parser.add_argument("--width", type=float, default=68.0, help="Used for NEW calibration only")
    parser.add_argument("--frame-count", type=int, help="Analyzed frames, including empty frames")
    parser.add_argument(
        "--no-preview", action="store_true", help="No map player; requires saved corners"
    )
    args = parser.parse_args(argv)
    metadata = video_metadata(args.video)
    if not 0 <= args.calibration_frame < metadata["frames"]:
        parser.error("--calibration-frame must be inside the source video")
    if args.frame_count is not None and not 0 < args.frame_count <= metadata["frames"]:
        parser.error("--frame-count must be between 1 and the source frame count")
    output_csv = args.output_dir / "detections_meters.csv"
    map_video = args.output_dir / "pitch_map.mp4"
    map_image = args.output_dir / "pitch_map_last.png"
    map_summary = args.output_dir / "pitch_map_summary.json"
    region_path = args.regions
    if region_path is None and args.video.resolve() == (PROJECT_ROOT / "test2.mp4").resolve():
        candidate = PROJECT_ROOT / "roi_config.json"
        if candidate.exists():
            region_path = candidate
    inputs = {args.video.resolve(), args.csv.resolve()}
    if region_path is not None:
        inputs.add(region_path.resolve())
    outputs = {p.resolve() for p in (output_csv, map_video, map_image, map_summary)}
    if inputs & outputs or args.calibration.resolve() in inputs | outputs:
        parser.error("Video, input CSV, calibration, and output files must have distinct paths")
    if args.select_corners or args.select_lines or not args.calibration.exists():
        if args.no_preview:
            parser.error("Select pitch corners or boundary lines once without --no-preview")
        calibration = select_corners(
            args.video,
            metadata,
            args.calibration_frame,
            args.length,
            args.width,
            use_lines=args.select_lines,
        )
        calibration.save(args.calibration)
        print(f"Saved calibration in original-video pixels: {args.calibration}")
    else:
        calibration = PitchCalibration.load(args.calibration, metadata)
        print(
            f"Reusing calibration: {args.calibration} "
            f"({calibration.length:g} x {calibration.width:g} m)"
        )
    if args.calibrate_only:
        return
    by_frame, stats = convert_csv(args.csv, output_csv, calibration)
    frame_count = args.frame_count or analysis_frame_count(
        args.csv, metadata, stats["last_detection_frame"]
    )
    if frame_count <= stats["last_detection_frame"]:
        raise ValueError("--frame-count would omit CSV detections")
    regions = load_ground_regions(region_path, calibration) if region_path is not None else None
    bounds = render_maps(
        calibration,
        by_frame,
        frame_count,
        map_video,
        map_image,
        regions=regions,
        pitch_only=args.pitch_only,
    )
    stats.update(
        frames=frame_count,
        fps=metadata["fps"],
        source_video=str(args.video.resolve()),
        source_csv=str(args.csv.resolve()),
        calibration=str(args.calibration.resolve()),
        pitch_length_m=calibration.length,
        pitch_width_m=calibration.width,
        mapped_rows_are_frame_observations=True,
        display_scope="pitch_only" if args.pitch_only else "all_regions",
        map_bounds_m=list(bounds),
        region_config=str(region_path.resolve()) if region_path is not None else None,
        regions_meters={
            name: [polygon.tolist() for polygon in polygons]
            for name, polygons in (regions or {}).items()
        },
    )
    map_summary.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved: {output_csv}\nSaved: {map_video}\nSaved: {map_image}")
    print(
        f"Converted {stats['converted_people']} person observations; "
        f"{stats['outside_pitch']} outside pitch "
        f"({'hidden in pitch-only view' if args.pitch_only else 'included in ground map'})."
    )
    if not args.no_preview:
        preview_video(map_video)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError, InterruptedError) as exc:
        raise SystemExit(str(exc)) from exc
