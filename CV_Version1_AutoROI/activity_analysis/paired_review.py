"""Show paired original videos and activity results on the existing stadium map."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from baseline_bridge import load_source
from paired_context import read_csv, write_csv
from spatial import COLORS, Renderer, save_image

AMBER = (60, 195, 245)


class SequentialVideo:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open {path}")
        self.index = -1

    def frame(self, index):
        if index < self.index:
            raise ValueError("Source video time moved backwards")
        while self.index < index:
            if not self.cap.grab():
                raise ValueError(f"Source video ended before frame {index}")
            self.index += 1
        ok, frame = self.cap.retrieve()
        if not ok:
            raise ValueError(f"Could not decode frame {index}")
        return frame

    def close(self):
        self.cap.release()


def dashed_polygon(image, points, color):
    if len(points) < 3:
        return
    hull = cv2.convexHull(np.array(points, np.int32)).reshape(-1, 2)
    for a, b in zip(hull, np.roll(hull, -1, axis=0), strict=True):
        length = float(np.linalg.norm(b - a))
        for offset in range(0, int(length), 12):
            start = a + (b - a) * offset / max(length, 1.0)
            end = a + (b - a) * min(length, offset + 6) / max(length, 1.0)
            cv2.line(image, tuple(start.astype(int)), tuple(end.astype(int)), color, 1)


def draw_map(renderer, tick, people, outside, size):
    image = renderer.canvas(f"VERSION 1 | activity at {tick['time_s']:.2f}s")
    candidates = defaultdict(list)
    soccer_components = defaultdict(list)
    for row in people:
        point = renderer.point((row["x_m"], row["y_m"]))
        color = COLORS[row["activity"]]
        if row["valid"]:
            cell = np.floor([row["x_m"] / size, row["y_m"] / size]) * size
            cv2.rectangle(image, renderer.point(cell), renderer.point(cell + size), color, 1)
        cv2.circle(image, point, 5, color, -1 if row["valid"] else 1)
        cv2.putText(
            image,
            str(row["global_id"]),
            (point[0] + 5, point[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            color,
            1,
        )
        if row.get("group_state") == "context_candidate" and row.get("cluster_id") and row["valid"]:
            soccer_components[row["cluster_id"]].append(point)
        elif row.get("candidate_cluster_id") and row["valid"]:
            candidates[row["candidate_cluster_id"]].append(point)
    for points in candidates.values():
        dashed_polygon(image, points, (205, 205, 205))
    for name, points in soccer_components.items():
        dashed_polygon(image, points, COLORS["soccer"])
        center = np.mean(points, axis=0).astype(int)
        cv2.putText(
            image,
            name + " soccer?",
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (250, 210, 135),
            1,
        )
    for row in outside:
        point = renderer.point((row["x_m"], row["y_m"]))
        action = row.get("track_action", "unknown")
        color = COLORS.get(action, AMBER) if action in ("walking", "running") else AMBER
        cv2.drawMarker(image, point, color, cv2.MARKER_DIAMOND, 11, 2)
        prefix = "W" if row["camera"] == "wide" else "Z"
        label = prefix + row["local_key"].rsplit("_", 1)[-1]
        if action in ("walking", "running", "stationary"):
            label += ":" + action
        cv2.putText(
            image, label, (point[0] + 5, point[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1
        )
    return image


def annotate_source(frame, camera, index, t, raw, balls, identity, activities, track_actions=None):
    image = frame.copy()
    for row in raw.get(index, []):
        gid = identity.get(row["local_key"])
        track_action = (track_actions or {}).get((camera, index, row["local_key"]), "unknown")
        color = COLORS.get(activities.get(gid, track_action), COLORS["unknown"])
        x1, y1, x2, y2 = [round(float(row[k])) for k in ("x1", "y1", "x2", "y2")]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"G{gid}" if gid is not None else row["local_key"]
        if track_action in ("walking", "running", "stationary"):
            label += ":" + track_action
        cv2.putText(image, label, (x1, max(45, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for row in balls.get(index, []):
        center = (round(float(row["center_x"])), round(float(row["center_y"])))
        cv2.circle(image, center, 7, (230, 75, 230), 2)
    image = cv2.resize(image, (960, 540))
    cv2.rectangle(image, (0, 0), (960, 30), (22, 26, 22), -1)
    text = f"{camera.upper()} | source time {t:.2f}s | frame {index} | magenta: ball candidate"
    cv2.putText(image, text, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--track-actions", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    source = json.loads((args.context / "sources.json").read_text(encoding="utf-8"))
    analysis = json.loads((args.analysis / "comparison.json").read_text(encoding="utf-8"))
    data, zones, _ = load_source(Path(analysis["input_source"]))
    renderer = Renderer(data, zones)
    people_by_frame, raw_by_frame, ball_by_frame = defaultdict(list), {}, {}
    for row in read_csv(args.analysis / "D/people.csv"):
        for key in ("frame", "global_id"):
            row[key] = int(row[key])
        for key in ("x_m", "y_m"):
            row[key] = float(row[key])
        row["valid"] = row["valid"].lower() == "true"
        people_by_frame[row["frame"]].append(row)
    for camera in ("wide", "zoom"):
        raw_by_frame[camera], ball_by_frame[camera] = defaultdict(list), defaultdict(list)
        for r in read_csv(args.detections / camera / f"{camera}_raw_tracks.csv"):
            raw_by_frame[camera][int(r["frame_id"])].append(r)
        path = args.detections / f"ball/{camera}_ball_observations.csv"
        if path.exists():
            for r in read_csv(path):
                ball_by_frame[camera][int(r["frame_id"])].append(r)
    outside_bins = defaultdict(dict)
    track_actions = {}
    if args.track_actions:
        track_actions = {
            (r["camera"], int(r["source_frame"]), r["local_key"]): r["track_action"]
            for r in read_csv(args.track_actions)
        }
    for row in read_csv(args.context / "outside_pitch_observations.csv"):
        if (
            row["within_analysis_time"].lower() != "true"
            or row["approximate_region"] == "outside_saved_facilities"
        ):
            continue
        frame = int(row["analysis_frame"])
        row["x_m"], row["y_m"], row["time_s"] = (
            float(row["x_m"]),
            float(row["y_m"]),
            float(row["time_s"]),
        )
        current = outside_bins[frame].get(row["local_key"])
        row["track_action"] = track_actions.get(
            (row["camera"], int(row["source_frame"]), row["local_key"]), "unknown"
        )
        target = data["start"] + frame / data["fps"]
        if current is None or abs(row["time_s"] - target) < abs(current["time_s"] - target):
            outside_bins[frame][row["local_key"]] = row
    args.out.mkdir(parents=True, exist_ok=False)
    writer = cv2.VideoWriter(
        str(args.out / "version1_activity_review.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        data["fps"],
        (1920, 1080),
    )
    if not writer.isOpened():
        raise RuntimeError("Review video encoder could not be opened")
    caps = {c: SequentialVideo(Path(v["video"])) for c, v in source["cameras"].items()}
    overlay, sample_frames = [], []
    size = analysis["settings"]["grid_m"]
    timeline = read_csv(args.analysis / "D/timeline.csv")
    try:
        for index, tick in enumerate(timeline):
            tick["frame"], tick["time_s"] = int(tick["frame"]), float(tick["time_s"])
            people = people_by_frame[tick["frame"]]
            present_ids = {r["global_id"] for r in people}
            outside = [
                r
                for r in outside_bins[tick["frame"]].values()
                if not r["global_id"] or int(r["global_id"]) not in present_ids
            ]
            overlay.extend(outside)
            map_image = draw_map(renderer, tick, people, outside, size)
            canvas = np.full((1080, 1920, 3), (24, 29, 24), np.uint8)
            canvas[145:838, :960] = cv2.resize(map_image, (960, 693))
            cv2.putText(
                canvas,
                "VERSION 1 | ACTIVITY + STADIUM",
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (235, 242, 235),
                2,
            )
            cv2.putText(
                canvas,
                "version1.mp4 + version1_zoom.mp4",
                (25, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (190, 210, 190),
                1,
            )
            cv2.putText(
                canvas,
                f"Reference time {tick['time_s']:.2f}s | estimated camera offset "
                f"{source['clock']['offset_s']:+.5f}s",
                (25, 118),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.53,
                (180, 195, 180),
                1,
            )
            activities = {r["global_id"]: r["activity"] for r in people}
            for camera in ("wide", "zoom"):
                local_t = tick["time_s"]
                if camera == "zoom":
                    local_t = (local_t - source["clock"]["offset_s"]) / source["clock"]["scale"]
                source_index = round(local_t * source["cameras"][camera]["fps"])
                frame = caps[camera].frame(source_index)
                pane = annotate_source(
                    frame,
                    camera,
                    source_index,
                    local_t,
                    raw_by_frame[camera],
                    ball_by_frame[camera],
                    data["mapping"]["mapping"],
                    activities,
                    track_actions,
                )
                top = 0 if camera == "wide" else 540
                canvas[top : top + 540, 960:] = pane
            lines = [
                f"Measured pitch IDs: {len(people)} | outside projected tracklets: {len(outside)}",
                f"Confirmed groups: {tick['groups']} | unconfirmed components: "
                f"{tick.get('unconfirmed_candidates', '0')}",
                "Solid markers: pitch measurements. Hollow amber diamonds: outside projections.",
                "Dashed outlines: unconfirmed components. Track/court activity remains unverified.",
                "Camera synchronization and ball-ground contact are unverified.",
            ]
            if "soccer_game_count_status" in tick:
                count = tick["soccer_game_count"] or "unresolved"
                lines[1] = (
                    f"Soccer components: {tick['soccer_components']} | game hypothesis: {count}"
                )
                lines[2] = (
                    "Blue: soccer candidate. Green/orange diamonds: estimated track walk/run."
                )
                lines[3] = (
                    "Components are not separate games unless separation evidence supports it."
                )
            for i, line in enumerate(lines):
                cv2.putText(
                    canvas,
                    line,
                    (25, 890 + i * 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.51,
                    AMBER if i == 2 else (190, 200, 190),
                    1,
                )
            writer.write(canvas)
            if index in (0, len(timeline) // 2, len(timeline) - 1):
                save_image(args.out / f"review_{index:04d}.png", canvas)
                sample_frames.append(index)
            if index % 150 == 0:
                print(f"Rendered {index + 1}/{len(timeline)} paired review frames", flush=True)
    finally:
        writer.release()
        for cap in caps.values():
            cap.close()
    grid = read_csv(args.analysis / "D/occupancy.csv")
    for r in grid:
        for k in ("x_min_m", "y_min_m", "cell_size_m", "person_s"):
            r[k] = float(r[k])
    overview = renderer.render_grid(grid, "VERSION 1 | observed activity + outside-pitch context")
    cells = defaultdict(set)
    for r in overlay:
        cells[round(r["x_m"] / size), round(r["y_m"] / size)].add(r.get("track_action", "unknown"))
    for (x, y), actions in cells.items():
        color = (
            COLORS["running"]
            if "running" in actions
            else COLORS["walking"]
            if "walking" in actions
            else AMBER
        )
        cv2.drawMarker(
            overview, renderer.point((x * size, y * size)), color, cv2.MARKER_DIAMOND, 7, 1
        )
    cv2.putText(
        overview,
        "Amber diamonds: unvalidated outside-pitch projections; facility usage not confirmed",
        (25, 116),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        AMBER,
        1,
    )
    save_image(args.out / "version1_activity_map.png", overview)
    write_csv(
        args.out / "outside_overlay.csv",
        overlay,
        list(overlay[0]) if overlay else ["local_key", "x_m", "y_m"],
    )
    report = dict(
        sources=source["cameras"],
        frames=len(timeline),
        fps=data["fps"],
        analysis=str(args.analysis.resolve()),
        outside_overlay_rows=len(overlay),
        outside_region_counts=dict(Counter(r["approximate_region"] for r in overlay)),
        sync_verified=source["clock"]["verified_by_event"],
        ball_ground_validated=False,
        sample_frames=sample_frames,
        positions_and_global_ids_changed=False,
        outside_markers=(
            "Separate unvalidated source tracklets, not confirmed activity participants."
        ),
    )
    (args.out / "review.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.out)


if __name__ == "__main__":
    main()
