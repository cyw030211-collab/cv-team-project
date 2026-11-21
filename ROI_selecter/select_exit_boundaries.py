"""Select directed physical exit gates on an original frame, separate from ROI edges."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import cv2 as cv
import numpy as np
from pitch_homography import PROJECT_ROOT, video_metadata
from spatial_tracking import validate_exit_boundaries


def select_exits(video_path, output_path, frame_index=0):
    metadata = video_metadata(video_path)
    if not 0 <= frame_index < metadata["frames"]:
        raise ValueError("Frame index is outside the original video")
    output_path = Path(output_path)
    if output_path.resolve() == Path(video_path).resolve():
        raise ValueError("Exit JSON and source video must have distinct paths")
    gates = []
    if output_path.exists():
        gates = validate_exit_boundaries(
            json.loads(output_path.read_text(encoding="utf-8")), metadata
        )
    cap = cv.VideoCapture(str(video_path))
    try:
        cap.set(cv.CAP_PROP_POS_FRAMES, frame_index)
        ok, original = cap.read()
        if not ok:
            raise ValueError("Cannot read source frame")
    finally:
        cap.release()
    h, w = original.shape[:2]
    scale = min(1, 1280 / w, 720 / h)
    size = (round(w * scale), round(h * scale))
    ratios = np.array(size) / [w, h]
    clicks = []
    title = "Physical exits | 2 endpoints + 1 point on INSIDE side"
    message = ""

    def mouse(event, x, y, _flags, _param):
        if event == cv.EVENT_LBUTTONDOWN and len(clicks) < 3:
            clicks.append((np.array([x, y]) / ratios).tolist())

    try:
        cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(title, mouse)
        while True:
            image = cv.resize(original, size)
            for gate in gates:
                a, b = np.rint(np.asarray(gate["segment"]) * ratios).astype(int)
                inside = np.rint(np.asarray(gate["inside_point"]) * ratios).astype(int)
                cv.line(image, tuple(a), tuple(b), (0, 0, 255), 3)
                cv.circle(image, tuple(inside), 5, (0, 255, 0), -1)
                cv.putText(
                    image, gate["name"], tuple(a), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2
                )
            for point in clicks:
                cv.circle(
                    image,
                    tuple(np.rint(np.asarray(point) * ratios).astype(int)),
                    5,
                    (0, 255, 255),
                    -1,
                )
            cv.rectangle(image, (0, 0), (size[0], 95), (20, 20, 20), -1)
            for y, text in [
                (20, "Click: endpoint A, endpoint B, then a point on the INSIDE side."),
                (42, "A / Enter: add gate | Z: undo | R: clear gates | S: save | Esc: cancel"),
                (64, "Use actual departure gates. ROI transitions are NOT physical exits."),
                (86, message or f"Saved gates: {len(gates)} | Current points: {len(clicks)}/3"),
            ]:
                cv.putText(image, text, (8, y), cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv.imshow(title, image)
            key = cv.waitKey(30) & 0xFF
            if key == 27 or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                return None
            if key in (ord("z"), ord("Z")):
                if clicks:
                    clicks.pop()
                elif gates:
                    gates.pop()
            elif key in (ord("r"), ord("R")):
                gates.clear()
                clicks.clear()
            elif key in (ord("a"), ord("A"), 13) and len(clicks) == 3:
                name = f"exit_{uuid4().hex[:8]}"
                proposed = {"name": name, "segment": clicks[:2], "inside_point": clicks[2]}
                try:
                    validate_exit_boundaries(
                        {
                            "version": 1,
                            "coordinate_system": "original_video_pixels",
                            "video": metadata,
                            "gates": [proposed],
                        },
                        metadata,
                    )
                    gates.append(proposed)
                    clicks.clear()
                    message = ""
                except ValueError as error:
                    message = str(error)
            elif key in (ord("s"), ord("S")):
                if clicks:
                    message = (
                        "Add the current gate with A / Enter, or undo its points before saving."
                    )
                    continue
                data = {
                    "version": 1,
                    "coordinate_system": "original_video_pixels",
                    "video": metadata,
                    "selection_frame": frame_index,
                    "gates": gates,
                }
                validate_exit_boundaries(data, metadata)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                if output_path.exists():
                    backup = output_path.with_name(output_path.name + f".bak.{uuid4().hex[:8]}")
                    backup.write_bytes(output_path.read_bytes())
                temporary = output_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
                temporary.replace(output_path)
                print(f"Saved {len(gates)} physical exit gates: {output_path}")
                return data
    finally:
        cv.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=PROJECT_ROOT / "test2.mp4")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "exit_boundaries.json")
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()
    select_exits(args.video, args.output, args.frame)
