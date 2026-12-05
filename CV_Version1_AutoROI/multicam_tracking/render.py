"""Same-frame five-method maps and original-camera/baseline/improved review."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .data import read_csv


def save_image(path, image):
    cv2.imencode(".png", image)[1].tofile(str(path))


def map_panel(rows, cal, title, time_s, size=(640, 360)):
    width, height = size
    canvas = np.full((height, width, 3), (29, 35, 29), np.uint8)
    length, field_width = cal["soccer_dimensions_m"]
    scale = min((width - 70) / length, (height - 72) / field_width)
    ox = (width - length * scale) / 2
    oy = 50

    def point(x, y):
        return round(ox + x * scale), round(oy + (field_width - y) * scale)

    cv2.rectangle(canvas, point(0, field_width), point(length, 0), (62, 110, 63), -1)
    cv2.rectangle(canvas, point(0, field_width), point(length, 0), (220, 230, 220), 1)
    cv2.line(canvas, point(length / 2, 0), point(length / 2, field_width), (220, 230, 220), 1)
    cv2.circle(canvas, point(length / 2, field_width / 2), round(9.15 * scale), (220, 230, 220), 1)
    for x, direction in ((0, 1), (length, -1)):
        cv2.rectangle(
            canvas,
            point(x, field_width / 2 + 20.16),
            point(x + direction * 16.5, field_width / 2 - 20.16),
            (220, 230, 220),
            1,
        )
    visible = 0
    for r in rows:
        status = r.get("status", "measured")
        if status in ("rejected", "interpolated"):
            continue
        x, y = float(r["x_m"]), float(r["y_m"])
        if not np.isfinite([x, y]).all():
            continue
        pt = point(x, y)
        gid = int(r["global_id"])
        hue = np.uint8([[[gid * 37 % 180, 200, 245]]])
        color = tuple(int(x) for x in cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])
        solid = status == "measured"
        cv2.circle(canvas, pt, 5, color, -1 if solid else 1)
        cv2.putText(canvas, str(gid), (pt[0] + 5, pt[1] - 4), 0, 0.34, (240, 240, 240), 1)
        visible += status != "occluded_overlap"
    cv2.putText(
        canvas,
        f"{title} | {time_s:.2f}s | visible IDs {visible}",
        (12, 24),
        0,
        0.55,
        (235, 240, 235),
        1,
    )
    cv2.putText(
        canvas,
        "Hollow: tentative/predicted; counts are observations, not real people",
        (12, height - 10),
        0,
        0.36,
        (170, 190, 170),
        1,
    )
    return canvas


class Video:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.index = -1
        self.image = None
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open review source {path}")

    def frame(self, index):
        while self.index < index:
            ok, image = self.cap.read()
            if not ok:
                raise ValueError(f"Review source ended before frame {index}")
            self.index += 1
            self.image = image
        return self.image.copy()


def render_comparison(out, manifest, data):
    cv2.setNumThreads(2)
    out = Path(out)
    cal = data["calibration"]
    fps = data["fps"]
    methods = [m for m in ("Baseline", "A", "B", "C", "D") if (out / m).exists()]
    groups = {}
    for method in methods:
        groups[method] = defaultdict(list)
        for row in read_csv(out / method / "map/final_tracks.csv"):
            groups[method][int(row["frame"])].append(row)
    video_dir = out / "videos"
    video_dir.mkdir()
    writers = {
        name: cv2.VideoWriter(
            str(video_dir / f"{name}.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (1280, 1080 if name == "five_methods" else 720),
        )
        for name in ("five_methods", "camera_comparison")
    }
    if not all(w.isOpened() for w in writers.values()):
        raise RuntimeError("Comparison encoder unavailable")
    cameras = list(data["metadata"])
    if len(cameras) != 2:
        raise ValueError("Current review layout requires two cameras; tracker supports N cameras")
    caps = {
        c: Video(Path(manifest.get("videos", {}).get(c, data["metadata"][c]["source"])))
        for c in cameras
    }
    sync = data["mapping"]["sync"]
    try:
        for frame in range(data["frame_count"]):
            stamp = data["start"] + frame / fps
            panels = {m: map_panel(groups[m][frame], cal, m, stamp) for m in methods}
            tiled = np.full((1080, 1280, 3), (22, 28, 22), np.uint8)
            for index, m in enumerate(methods):
                y, x = divmod(index, 2)
                tiled[y * 360 : (y + 1) * 360, x * 640 : (x + 1) * 640] = panels[m]
            for i, line in enumerate(
                (
                    "Same detections / same output time axis",
                    "A: mapped covariance   B: persistent identity",
                    "C: OSNet auxiliary   D: combined + conservative fusion",
                    "Unverified synchronization disables cross-camera unions",
                    "Tentative observations retained; no real accuracy without labels",
                )
            ):
                cv2.putText(tiled, line, (650, 785 + i * 35), 0, 0.46, (215, 225, 215), 1)
            writers["five_methods"].write(tiled)
            composite = np.zeros((720, 1280, 3), np.uint8)
            for index, camera in enumerate(cameras):
                local = (
                    stamp if camera == cameras[0] else (stamp - sync["offset_s"]) / sync["scale"]
                )
                desired = max(0, round(local * data["metadata"][camera]["fps"]))
                image = cv2.resize(caps[camera].frame(desired), (640, 360))
                cv2.rectangle(image, (0, 0), (640, 25), (20, 25, 20), -1)
                cv2.putText(
                    image,
                    f"{camera} | local {local:.3f}s | frame {desired}",
                    (10, 18),
                    0,
                    0.46,
                    (240, 245, 240),
                    1,
                )
                composite[index * 360 : (index + 1) * 360, :640] = image
            composite[:360, 640:] = panels.get("Baseline", next(iter(panels.values())))
            composite[360:, 640:] = panels.get("D", next(iter(panels.values())))
            writers["camera_comparison"].write(composite)
            if frame in (0, data["frame_count"] // 2, data["frame_count"] - 1):
                save_image(video_dir / f"review_{frame:04d}.png", composite)
                save_image(video_dir / f"methods_{frame:04d}.png", tiled)
            if frame % 150 == 0:
                print("Rendered", frame + 1, "/", data["frame_count"], flush=True)
    finally:
        for writer in writers.values():
            writer.release()
        for cap in caps.values():
            cap.cap.release()
    validation = {}
    for name in writers:
        path = video_dir / f"{name}.mp4"
        cap = cv2.VideoCapture(str(path))
        count = 0
        while cap.grab():
            ok, image = cap.retrieve()
            if not ok:
                raise RuntimeError("Comparison video decode failed")
            count += 1
        cap.release()
        if count != data["frame_count"]:
            raise RuntimeError("Comparison frame count mismatch")
        validation[name] = dict(frames=count, fps=fps)
    (video_dir / "validation.json").write_text(
        __import__("json").dumps(validation, indent=2), encoding="utf-8"
    )
