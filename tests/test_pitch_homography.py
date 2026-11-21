"""Metric projection, calibration reuse, CSV preservation, and map synchronization."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ROI_selecter"))
from pitch_homography import (  # noqa: E402
    PitchCalibration,
    analysis_frame_count,
    convert_csv,
    corners_from_boundary_lines,
    draw_pitch,
    ground_bounds,
    load_ground_regions,
    main,
    render_maps,
    select_corners,
    video_metadata,
)

VIDEO = {
    "name": "test2.mp4",
    "size": [1920, 1080],
    "sha256": "test-hash",
    "fps": 30.0,
    "frames": 100,
}
CORNERS = [[500, 200], [1400, 200], [1800, 900], [100, 900]]


class GeometryTests(unittest.TestCase):
    def test_boundary_lines_recover_offscreen_corners_and_survive_reload(self):
        video = dict(VIDEO, size=[640, 600])
        boundaries = [
            [[100, 100], [500, 100]],
            [[500, 100], [600, 300]],
            [[200, 500], [550, 500]],
            [[100, 100], [0, 300]],
        ]
        expected = [[100, 100], [500, 100], [700, 500], [-100, 500]]
        calibration = PitchCalibration.from_boundary_lines(boundaries, video)
        np.testing.assert_allclose(calibration.corners, expected, atol=1e-3)
        np.testing.assert_allclose(
            calibration.transform(expected), [[0, 0], [0, 68], [105, 68], [105, 0]], atol=1e-3
        )
        with self.assertRaises(ValueError):
            PitchCalibration(expected, video)  # Raw off-screen clicks are still rejected.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            calibration.save(path)
            loaded = PitchCalibration.load(path, video)
        np.testing.assert_allclose(loaded.corners, expected, atol=1e-3)
        self.assertEqual(loaded.boundary_lines, boundaries)

    def test_boundary_lines_reject_parallel_and_short_observations(self):
        boundaries = [[[10, 10], [100, 10]]] * 4
        with self.assertRaisesRegex(ValueError, "parallel"):
            corners_from_boundary_lines(boundaries, VIDEO)
        boundaries = [[[10, 10], [12, 10]]] * 4
        with self.assertRaisesRegex(ValueError, "widely separated"):
            corners_from_boundary_lines(boundaries, VIDEO)

    def test_eight_point_line_selector_preserves_offscreen_intersections(self):
        video = dict(VIDEO, size=[640, 600])
        source = np.zeros((600, 640, 3), np.uint8)
        callback = None

        class Capture:
            def set(self, *_args):
                pass

            def read(self):
                return True, source

            def release(self):
                pass

        def register(_title, handler):
            nonlocal callback
            callback = handler

        def click_and_save(_delay):
            for x, y in [
                (100, 100),
                (500, 100),
                (500, 100),
                (600, 300),
                (200, 500),
                (550, 500),
                (100, 100),
                (0, 300),
            ]:
                callback(cv.EVENT_LBUTTONDOWN, x, y, 0, None)
            return ord("s")

        with (
            patch("pitch_homography.cv.VideoCapture", return_value=Capture()),
            patch("pitch_homography.cv.namedWindow"),
            patch("pitch_homography.cv.setMouseCallback", side_effect=register),
            patch("pitch_homography.cv.imshow"),
            patch("pitch_homography.cv.waitKey", side_effect=click_and_save),
            patch("pitch_homography.cv.getWindowProperty", return_value=1),
            patch("pitch_homography.cv.destroyAllWindows"),
        ):
            calibration = select_corners("unused.mp4", video, 0, 105, 68, use_lines=True)
        np.testing.assert_allclose(
            calibration.corners, [[100, 100], [500, 100], [700, 500], [-100, 500]], atol=1e-3
        )

    def test_selector_stores_original_pixels_after_display_resize(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        callback = None

        class Capture:
            def set(self, *_args):
                pass

            def read(self):
                return True, frame

            def release(self):
                pass

        def register(_title, handler):
            nonlocal callback
            callback = handler

        def click_and_save(_delay):
            # 1920x1080 is displayed at 1280x720. Deliberately undo a wrong click.
            callback(cv.EVENT_LBUTTONDOWN, 1, 1, 0, None)
            callback(cv.EVENT_RBUTTONDOWN, 1, 1, 0, None)
            for x, y in [(300, 150), (900, 150), (1200, 600), (100, 600)]:
                callback(cv.EVENT_LBUTTONDOWN, x, y, 0, None)
            return ord("s")

        with (
            patch("pitch_homography.cv.VideoCapture", return_value=Capture()),
            patch("pitch_homography.cv.namedWindow"),
            patch("pitch_homography.cv.setMouseCallback", side_effect=register),
            patch("pitch_homography.cv.imshow"),
            patch("pitch_homography.cv.waitKey", side_effect=click_and_save),
            patch("pitch_homography.cv.getWindowProperty", return_value=1),
            patch("pitch_homography.cv.destroyAllWindows"),
        ):
            calibration = select_corners("unused.mp4", VIDEO, 0, 105, 68)
        np.testing.assert_allclose(
            calibration.corners, [[450, 225], [1350, 225], [1800, 900], [150, 900]]
        )

    def test_corners_and_center_round_trip_in_perspective(self):
        calibration = PitchCalibration(CORNERS, VIDEO)
        meters = np.array([[0, 0], [0, 68], [105, 68], [105, 0], [52.5, 34], [20, 12]])
        original = cv.perspectiveTransform(
            meters.reshape(1, -1, 2), np.linalg.inv(calibration.matrix)
        )[0]
        np.testing.assert_allclose(original[:4], CORNERS, atol=1e-5)
        np.testing.assert_allclose(calibration.transform(original), meters, atol=1e-5)
        self.assertTrue(calibration.contains(105, 68))
        self.assertFalse(calibration.contains(-0.1, 30))

    def test_degenerate_crossed_reversed_and_out_of_frame_points_are_rejected(self):
        for corners in [
            [[1, 1]] * 4,
            [[10, 10], [20, 20], [30, 30], [40, 40]],
            [CORNERS[i] for i in [0, 2, 1, 3]],
            list(reversed(CORNERS)),
            [[-1, 2], *CORNERS[1:]],
            [[float("nan"), 2], *CORNERS[1:]],
        ]:
            with self.subTest(corners=corners), self.assertRaises(ValueError):
                PitchCalibration(corners, VIDEO)
        for length in [0, -1, float("inf")]:
            with self.assertRaises(ValueError):
                PitchCalibration(CORNERS, VIDEO, length=length)

    def test_horizon_is_not_misreported_as_origin(self):
        calibration = PitchCalibration(CORNERS, VIDEO)
        calibration.matrix = np.array([[1, 0, 0], [0, 1, 0], [0, 1, -10]], dtype=float)
        self.assertTrue(np.isnan(calibration.transform([[20, 10]])).all())

    def test_calibration_round_trip_and_wrong_video_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            original = PitchCalibration(CORNERS, VIDEO, frame=10)
            original.save(path)
            loaded = PitchCalibration.load(path, VIDEO)
            np.testing.assert_allclose(original.matrix, loaded.matrix)
            self.assertEqual(loaded.frame, 10)
            with self.assertRaisesRegex(ValueError, "different video"):
                PitchCalibration.load(path, dict(VIDEO, sha256="other"))


class PipelineTests(unittest.TestCase):
    def test_ground_map_draws_track_and_basketball_people_outside_pitch(self):
        calibration = PitchCalibration(CORNERS, VIDEO)
        people = [
            {"x": 50, "y": 34, "inside": True, "track_id": "1", "region": "football"},
            {"x": 112, "y": 74, "inside": False, "track_id": "2", "region": "track"},
            {"x": 130, "y": 30, "inside": False, "track_id": "3", "region": "basketball"},
        ]
        bounds = ground_bounds(calibration, people)
        image = draw_pitch(calibration, people, 0, 30, bounds=bounds)
        xmin, ymin, xmax, ymax = bounds
        scale = min(9, 1150 / (xmax - xmin), 660 / (ymax - ymin))
        for person, color in zip(
            people, [(60, 245, 255), (0, 165, 255), (255, 160, 80)], strict=True
        ):
            x = round(65 + (person["x"] - xmin) * scale)
            y = round(105 + (person["y"] - ymin) * scale)
            np.testing.assert_array_equal(image[y, x], color)
        # A person farther away also expands the map instead of being discarded.
        far_away = dict(people[1], x=-200, y=150)
        expanded = ground_bounds(calibration, [*people, far_away])
        self.assertLess(expanded[0], -200)
        self.assertGreater(expanded[3], 150)

    def test_all_roi_polygons_share_the_saved_pitch_transform(self):
        calibration = PitchCalibration(CORNERS, VIDEO)
        config = {
            "football": [CORNERS],
            "track": [[[1450, 300], [1600, 500], [1550, 600]]],
            "basketball": [[[300, 950], [1500, 950], [1600, 1000], [200, 1000]]],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "regions.json"
            path.write_text(json.dumps(config))
            regions = load_ground_regions(path, calibration)
        self.assertEqual(set(regions), {"football", "track", "basketball"})
        for name, polygons in config.items():
            np.testing.assert_allclose(regions[name][0], calibration.transform(polygons[0]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            person = {"x": 130, "y": 30, "inside": False, "track_id": "3", "region": "basketball"}
            bounds = render_maps(
                calibration, {0: [person]}, 2, root / "map.mp4", root / "last.png", regions=regions
            )
            image = cv.imdecode(np.fromfile(root / "last.png", np.uint8), cv.IMREAD_COLOR)
            expected = draw_pitch(calibration, [], 1, 30, bounds=bounds, regions=regions)
            np.testing.assert_array_equal(image, expected)

    def test_csv_preserves_all_rows_and_does_not_clip_or_project_balls(self):
        calibration = PitchCalibration([[0, 0], [680, 0], [680, 1050], [0, 1050]], VIDEO)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "detections.csv"
            target = Path(directory) / "meters.csv"
            source.write_text(
                "frame,region,class_id,track_id,foot_x,foot_y,custom\n"
                "0,football,0,1,340,525,keep\n"
                "2,track,0,2,800,525,outside\n"
                "2,football,32,,,,ball\n"
                "3,football,0,,,,missing\n",
                encoding="utf-8",
            )
            frames, stats = convert_csv(source, target, calibration)
            with target.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["custom"], "keep")
            self.assertEqual(float(rows[0]["x_meter"]), 52.5)
            self.assertEqual(float(rows[0]["y_meter"]), 34)
            self.assertEqual(rows[1]["in_pitch"], "0")
            self.assertEqual(float(rows[1]["y_meter"]), 80)
            self.assertEqual(rows[2]["x_meter"], "")
            self.assertEqual(rows[3]["y_meter"], "")
            self.assertEqual(stats["last_detection_frame"], 3)
            self.assertEqual(stats["outside_pitch"], 1)
            self.assertNotIn(1, frames)
            self.assertNotIn("x_meter", source.read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "separate output"):
                convert_csv(source, source, calibration)

    def test_invalid_csv_does_not_replace_existing_output(self):
        calibration = PitchCalibration(CORNERS, VIDEO)
        with tempfile.TemporaryDirectory() as directory:
            source, target = (Path(directory) / name for name in ["bad.csv", "meters.csv"])
            target.write_text("previous result", encoding="utf-8")
            for content in [
                "frame,foot_x,foot_y\n0,nan,5\n",
                "frame,foot_x,foot_y\n100,5,5\n",
                "frame,center_x,center_y\n0,5,5\n",
            ]:
                source.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    convert_csv(source, target, calibration)
                self.assertEqual(target.read_text(), "previous result")

    def test_map_video_and_cli_keep_empty_frames_and_source_fps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "source.mp4"
            writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(np.zeros((240, 320, 3), np.uint8))
            writer.release()
            metadata = video_metadata(video)
            calibration = PitchCalibration([[10, 10], [300, 10], [300, 220], [10, 220]], metadata)
            config = root / "corners.json"
            calibration.save(config)
            source = root / "detections.csv"
            source.write_text("frame,class_id,foot_x,foot_y\n0,0,155,115\n", encoding="utf-8")
            (root / "summary.json").write_text(
                json.dumps(
                    {
                        "original_size": [320, 240],
                        "source_fps": 10.0,
                        "metrics": {"frames": 5},
                    }
                )
            )
            self.assertEqual(analysis_frame_count(source, metadata, 0), 5)
            output = root / "output"
            main(
                [
                    "--video",
                    str(video),
                    "--csv",
                    str(source),
                    "--calibration",
                    str(config),
                    "--output-dir",
                    str(output),
                    "--no-preview",
                ]
            )
            cap = cv.VideoCapture(str(output / "pitch_map.mp4"))
            try:
                self.assertEqual(cap.get(cv.CAP_PROP_FRAME_COUNT), 5)
                self.assertEqual(cap.get(cv.CAP_PROP_FPS), 10)
                decoded = 0
                while cap.read()[0]:
                    decoded += 1
                self.assertEqual(decoded, 5)
            finally:
                cap.release()
            image = cv.imdecode(
                np.fromfile(output / "pitch_map_last.png", np.uint8), cv.IMREAD_COLOR
            )
            expected = draw_pitch(calibration, [], 4, 10)
            np.testing.assert_array_equal(image, expected)
            self.assertEqual(
                json.loads((output / "pitch_map_summary.json").read_text())["frames"], 5
            )

    def test_header_only_csv_uses_summary_and_renders_empty_map(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "detections.csv"
            source.write_text("frame,foot_x,foot_y\n")
            (root / "summary.json").write_text(
                json.dumps(
                    {
                        "original_size": VIDEO["size"],
                        "source_fps": 30.0,
                        "metrics": {"frames": 2},
                    }
                )
            )
            frames, stats = convert_csv(
                source, root / "meters.csv", PitchCalibration(CORNERS, VIDEO)
            )
            self.assertEqual(analysis_frame_count(source, VIDEO, stats["last_detection_frame"]), 2)
            render_maps(
                PitchCalibration(CORNERS, VIDEO), frames, 2, root / "map.mp4", root / "last.png"
            )
            self.assertTrue((root / "map.mp4").stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
