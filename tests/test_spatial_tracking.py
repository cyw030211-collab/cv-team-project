"""Known-identity scenarios for absence, ambiguity, transitions, and explicit exits."""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ROI_selecter"))
from pitch_homography import video_metadata  # noqa: E402
from roi_analysis import object_inside  # noqa: E402
from roi_tracking import file_hash  # noqa: E402
from roi_tracking import main as run_comparison
from select_exit_boundaries import select_exits  # noqa: E402
from spatial_tracking import (  # noqa: E402
    EXITED,
    MISSING,
    OBSERVED,
    UNCERTAIN,
    SpatialTracker,
    exit_observation_regions,
    load_settings,
    validate_exit_boundaries,
)

REGIONS = {
    "football": [[[0, 20], [100, 20], [100, 140], [0, 140]]],
    "track": [[[100, 20], [140, 20], [140, 140], [100, 140]]],
    "basketball": [[[140, 20], [240, 20], [240, 140], [140, 140]]],
}
SHAPE = (180, 260)


def person(x, y=80, confidence=0.9, hint=None, height=40):
    return {
        "bbox": [x - 5, y - height, x + 5, y],
        "conf": confidence,
        "track_id": hint,
        "class_id": 0,
        "region": "football",
    }


class HintsOnly:
    def update(self, items, _shape, _image=None):
        return items


def tracker(**overrides):
    settings = load_settings()
    settings.update(overrides)
    return SpatialTracker(10, REGIONS, settings, byte_tracker=HintsOnly())


def observed(rows):
    return [row for row in rows if row["is_observed"]]


class SpatialTrackingTests(unittest.TestCase):
    def test_local_exit_line_does_not_exclude_distant_initial_interior_people(self):
        gate = {"name": "local", "segment": [[80, 30], [80, 130]], "inside_point": [70, 80]}
        engine = SpatialTracker(10, REGIONS, load_settings(), [gate], HintsOnly())
        rows = observed(engine.update(0, [person(50), person(180)], SHAPE))
        self.assertEqual([row["track_id"] for row in rows], [1, 2])
        self.assertTrue(all(row["state"] == OBSERVED for row in rows))

    def test_physical_exit_outside_sport_rois_has_its_own_observation_band(self):
        gate = {"name": "edge", "segment": [[250, 30], [250, 130]], "inside_point": [240, 80]}
        regions = exit_observation_regions([gate], [260, 180], 32, 8)
        corridor = regions["exit_gate:edge"]
        self.assertFalse(
            object_inside(person(255)["bbox"], [np.int32(REGIONS["basketball"][0])], 0)
        )
        self.assertTrue(object_inside(person(255)["bbox"], corridor, 0))
        self.assertTrue(
            all((polygon[:, 0] >= 0).all() and (polygon[:, 0] < 260).all() for polygon in corridor)
        )
        engine = SpatialTracker(10, REGIONS, load_settings(), [gate], HintsOnly())
        for frame, x in enumerate([239, 243, 247, 251, 255, 257]):
            rows = observed(engine.update(frame, [person(x)], SHAPE))
        self.assertEqual(rows[0]["state"], EXITED)
        self.assertTrue(any(event["event"] == "exit_confirmed" for event in engine.events))

    def test_unassigned_weak_candidate_does_not_override_clear_byte_continuity(self):
        engine = tracker()
        engine.update(0, [person(40, hint=1)], SHAPE)
        rows = observed(engine.update(1, [person(42, hint=1), person(43, confidence=0.09)], SHAPE))
        strong = next(row for row in rows if row["reportable_detection"])
        self.assertEqual(strong["track_id"], 1)
        self.assertEqual(strong["state"], OBSERVED)
        weak = next(row for row in rows if not row["reportable_detection"])
        self.assertIsNone(weak["track_id"])

    def test_stale_missing_candidate_cannot_disrupt_reliable_current_bytetrack_match(self):
        engine = tracker()
        engine.update(0, [person(40, hint=1), person(55, hint=2)], SHAPE)
        for frame, x in enumerate([42, 44, 46, 48, 50], start=1):
            rows = observed(engine.update(frame, [person(x, hint=1)], SHAPE))
            self.assertEqual(rows[0]["track_id"], 1)
            self.assertEqual(rows[0]["state"], OBSERVED)

    def test_time_limits_use_video_seconds_at_different_frame_rates(self):
        for fps in [10, 20]:
            engine = SpatialTracker(fps, REGIONS, load_settings(), byte_tracker=HintsOnly())
            engine.update(0, [person(50)], SHAPE)
            for frame in range(1, int(fps * 0.5) + 1):
                rows = engine.update(frame, [], SHAPE)
                self.assertTrue(rows[0]["is_prediction"])
            rows = engine.update(int(fps * 0.5) + 1, [], SHAPE)
            self.assertFalse(rows[0]["is_prediction"])
            self.assertTrue(rows[0]["retained"])

    def test_gate_selector_saves_original_coordinates_and_reuses_them(self):
        metadata = {"sha256": "test", "size": [260, 180], "frames": 10, "fps": 10}
        callback = None
        calls = 0

        class Capture:
            def set(self, *_args):
                pass

            def read(self):
                return True, np.zeros((*SHAPE, 3), np.uint8)

            def release(self):
                pass

        def register(_name, handler):
            nonlocal callback
            callback = handler

        def add_and_save(_delay):
            nonlocal calls
            calls += 1
            if calls == 1:
                for x, y in [(230, 30), (230, 130), (220, 80)]:
                    callback(cv.EVENT_LBUTTONDOWN, x, y, 0, None)
                return ord("a")
            return ord("s")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "exits.json"
            with (
                patch("select_exit_boundaries.video_metadata", return_value=metadata),
                patch("select_exit_boundaries.cv.VideoCapture", return_value=Capture()),
                patch("select_exit_boundaries.cv.namedWindow"),
                patch("select_exit_boundaries.cv.setMouseCallback", side_effect=register),
                patch("select_exit_boundaries.cv.imshow"),
                patch("select_exit_boundaries.cv.waitKey", side_effect=add_and_save),
                patch("select_exit_boundaries.cv.getWindowProperty", return_value=1),
                patch("select_exit_boundaries.cv.destroyAllWindows"),
            ):
                select_exits("source.mp4", output)
            data = json.loads(output.read_text())
            gates = validate_exit_boundaries(data, metadata)
            self.assertEqual(gates[0]["segment"], [[230, 30], [230, 130]])
            self.assertEqual(gates[0]["inside_point"], [220, 80])

    def test_start_inside_is_registered_even_with_no_prior_track_observation(self):
        engine = tracker()
        rows = observed(engine.update(0, [person(50), person(180)], SHAPE))
        self.assertEqual([row["track_id"] for row in rows], [1, 2])
        self.assertEqual([row["region"] for row in rows], ["football", "basketball"])
        self.assertTrue(all(row["state"] == OBSERVED for row in rows))

    def test_short_gap_predicts_motion_and_reconnects_despite_new_byte_id(self):
        engine = tracker(prediction_sec=0.3)
        engine.update(0, [person(40, hint=7)], SHAPE)
        engine.update(1, [person(44, hint=7)], SHAPE)
        rows = engine.update(2, [], SHAPE)
        self.assertEqual(rows[0]["state"], MISSING)
        self.assertTrue(rows[0]["is_prediction"])
        self.assertFalse(rows[0]["is_observed"])
        self.assertGreater(rows[0]["foot_x"], 44)
        self.assertAlmostEqual(rows[0]["time_since_seen_sec"], 0.1)
        self.assertEqual(engine.counts["observed"], 0)
        self.assertEqual(engine.counts["missing_retained"], 1)
        rows = observed(engine.update(3, [person(50, hint=99)], SHAPE))
        self.assertEqual(rows[0]["track_id"], 1)
        self.assertEqual(rows[0]["byte_track_id"], 99)
        self.assertTrue(any(event["event"] == "reconnected" for event in engine.events))

    def test_prediction_ends_before_reconnection_wait_ends(self):
        engine = tracker(prediction_sec=0.2, reconnect_sec=1)
        engine.update(0, [person(40)], SHAPE)
        for frame in range(1, 6):
            rows = engine.update(frame, [], SHAPE)
        self.assertFalse(rows[0]["displayed"])
        self.assertFalse(rows[0]["is_prediction"])
        self.assertTrue(rows[0]["retained"])
        rows = observed(engine.update(6, [person(40)], SHAPE))
        self.assertEqual(rows[0]["track_id"], 1)

    def test_internal_missing_timeout_is_uncertainty_not_exit_and_is_finite(self):
        engine = tracker(
            prediction_sec=0.1, reconnect_sec=0.5, interior_timeout_sec=0.8, track_timeout_sec=0.8
        )
        engine.update(0, [person(40)], SHAPE)
        for frame in range(1, 9):
            rows = engine.update(frame, [], SHAPE)
            self.assertEqual(rows[0]["state"], MISSING if frame <= 5 else UNCERTAIN)
        rows = engine.update(9, [], SHAPE)
        self.assertEqual(rows[0]["state"], UNCERTAIN)
        self.assertEqual(rows[0]["reason"], "missing_timeout")
        self.assertFalse(rows[0]["retained"])
        self.assertEqual(engine.update(10, [], SHAPE), [])
        self.assertFalse(any(event["event"] == "exit_confirmed" for event in engine.events))

    def test_crossing_is_uncertain_instead_of_forcing_ids_and_can_resolve(self):
        engine = tracker()
        engine.update(0, [person(40, hint=1), person(80, hint=2)], SHAPE)
        engine.update(1, [person(50, hint=1), person(70, hint=2)], SHAPE)
        # Contradictory ByteTrack hints must not force a confident association.
        rows = engine.update(2, [person(60, hint=2), person(60, hint=1)], SHAPE)
        actual = observed(rows)
        self.assertTrue(all(row["track_id"] is None for row in actual))
        self.assertTrue(all(row["state"] == UNCERTAIN for row in actual))
        self.assertEqual(set(json.loads(actual[0]["candidate_ids"])), {1, 2})
        rows = engine.update(3, [], SHAPE)
        self.assertTrue(all(row["state"] == UNCERTAIN and not row["displayed"] for row in rows))
        actual = observed(engine.update(4, [person(70), person(50)], SHAPE))
        self.assertTrue(all(row["track_id"] is None for row in actual))
        actual = observed(engine.update(5, [person(80), person(40)], SHAPE))
        by_x = {round(row["foot_x"]): row["track_id"] for row in actual}
        self.assertEqual(by_x, {80: 1, 40: 2})

    def test_roi_hysteresis_and_football_track_basketball_keep_same_identity(self):
        engine = tracker(region_margin_px=3, region_confirm_frames=2)
        positions = [95, 101, 99, 102, 104, 105, 120, 138, 144, 146]
        regions = []
        for frame, x in enumerate(positions):
            rows = observed(engine.update(frame, [person(x)], SHAPE))
            self.assertEqual(rows[0]["track_id"], 1)
            self.assertNotEqual(rows[0]["state"], EXITED)
            regions.append(rows[0]["region"])
        self.assertEqual(regions[:5], ["football"] * 5)
        self.assertEqual(regions[5:9], ["track"] * 4)
        self.assertEqual(regions[-1], "basketball")

    def test_actual_exit_requires_directed_finite_gate_and_observed_confirmation(self):
        gate = {"name": "right_exit", "segment": [[230, 30], [230, 130]], "inside_point": [220, 80]}
        settings = load_settings()
        engine = SpatialTracker(10, REGIONS, settings, [gate], HintsOnly())
        states = []
        for frame, x in enumerate([225, 227, 229, 231, 233, 235]):
            rows = observed(engine.update(frame, [person(x)], SHAPE))
            states.append(rows[0]["state"])
        self.assertEqual(states[:-1], [OBSERVED] * 5)
        self.assertEqual(states[-1], EXITED)
        self.assertEqual(engine.memories, {})
        row = observed(engine.update(6, [person(237)], SHAPE))[0]
        self.assertEqual(row["state"], UNCERTAIN)
        self.assertEqual(row["reason"], "outside_exit_boundary")
        self.assertIsNone(row["track_id"])
        self.assertEqual(engine.counts["observed"], 0)

    def test_missing_near_gate_and_crossing_roi_never_proves_exit(self):
        gate = {"name": "right_exit", "segment": [[230, 30], [230, 130]], "inside_point": [220, 80]}
        engine = SpatialTracker(10, REGIONS, load_settings(), [gate], HintsOnly())
        engine.update(0, [person(225)], SHAPE)
        rows = engine.update(1, [], SHAPE)
        self.assertEqual(rows[0]["state"], MISSING)
        self.assertFalse(any(event["event"] == "exit_confirmed" for event in engine.events))

    def test_displacement_and_size_gates_reject_implausible_reidentification(self):
        engine = tracker()
        engine.update(0, [person(40, hint=1)], SHAPE)
        engine.update(1, [], SHAPE)
        rows = observed(engine.update(2, [person(90, hint=1, height=130)], SHAPE))
        self.assertNotEqual(rows[0]["track_id"], 1)

    def test_empty_frames_must_be_processed_and_weak_new_is_not_a_fake_identity(self):
        engine = tracker()
        rows = observed(engine.update(0, [person(40, confidence=0.09)], SHAPE))
        self.assertIsNone(rows[0]["track_id"])
        self.assertFalse(rows[0]["reportable_detection"])
        with self.assertRaises(ValueError):
            engine.update(2, [], SHAPE)

    def test_roi_margin_admits_only_near_boundary_people(self):
        polygon = np.int32(REGIONS["football"][0])
        near = person(104)["bbox"]
        self.assertFalse(object_inside(near, [polygon], 0))
        self.assertTrue(object_inside(near, [polygon], 0, person_margin=8))
        self.assertFalse(object_inside(person(115)["bbox"], [polygon], 0, person_margin=8))

    def test_exit_file_checks_video_identity_and_gate_geometry(self):
        metadata = {"sha256": "test", "size": [260, 180]}
        data = {
            "version": 1,
            "coordinate_system": "original_video_pixels",
            "video": metadata,
            "gates": [
                {"name": "right", "segment": [[230, 30], [230, 130]], "inside_point": [220, 80]}
            ],
        }
        self.assertEqual(len(validate_exit_boundaries(data, metadata)), 1)
        with self.assertRaises(ValueError):
            validate_exit_boundaries(data, dict(metadata, sha256="other"))
        data["gates"][0]["inside_point"] = [230, 80]
        with self.assertRaises(ValueError):
            validate_exit_boundaries(data, metadata)

    def test_setting_validation_rejects_accidental_early_candidate_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({"candidate_conf": 0.2}))
            with self.assertRaises(ValueError):
                load_settings(path)
            path.write_text(json.dumps({"prediction_sec": 8}))
            with self.assertRaises(ValueError):
                load_settings(path)


@unittest.skipUnless(importlib.util.find_spec("ultralytics"), "Optional ByteTrack not installed")
class ByteTrackIntegrationTests(unittest.TestCase):
    def test_replay_preserves_originals_and_predictions_never_inflate_detection_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video, csv_path, regions_path = (
                root / name for name in ["source.mp4", "detections.csv", "regions.json"]
            )
            writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"mp4v"), 10, (260, 180))
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(np.zeros((180, 260, 3), np.uint8))
            writer.release()
            csv_path.write_text(
                "frame,time_sec,region,class_id,confidence,x1,y1,x2,y2\n"
                "0,0,football,0,0.9,45,40,55,80\n"
                "4,0.4,football,0,0.9,46,40,56,80\n"
            )
            regions_path.write_text(json.dumps(REGIONS))
            exits = root / "exits.json"
            exits.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "coordinate_system": "original_video_pixels",
                        "video": video_metadata(video),
                        "gates": [],
                    }
                )
            )
            original_hash = file_hash(csv_path)
            argv = [
                "--video",
                str(video),
                "--regions",
                str(regions_path),
                "--detections-csv",
                str(csv_path),
                "--exits",
                str(exits),
                "--output-dir",
                str(root / "result"),
            ]
            output, summary = run_comparison(argv)
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["baseline_metrics"]["detections"], 2)
            self.assertEqual(summary["enhanced_observation_metrics"]["detections"], 2)
            self.assertEqual(summary["predicted_rows"], 3)
            self.assertTrue(summary["originals_unchanged"])
            self.assertEqual(file_hash(csv_path), original_hash)
            cap = cv.VideoCapture(str(output / "enhanced.mp4"))
            self.assertEqual(cap.get(cv.CAP_PROP_FRAME_COUNT), 5)
            cap.release()
            with (output / "enhanced_tracks.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(row["track_id"] == "1" for row in rows))
            self.assertTrue(all(row["is_observed"] == "False" for row in rows[1:4]))
            self.assertTrue(all(row["reportable_detection"] == "False" for row in rows[1:4]))
            saved_hash = file_hash(output / "summary.json")
            with self.assertRaises(FileExistsError):
                run_comparison(argv)
            self.assertEqual(file_hash(output / "summary.json"), saved_hash)

    def test_low_confidence_continues_an_existing_global_bytetrack_identity(self):
        engine = SpatialTracker(10, REGIONS)
        first = observed(engine.update(0, [person(40)], SHAPE))[0]
        low = observed(engine.update(1, [person(40, confidence=0.09)], SHAPE))[0]
        self.assertEqual(first["track_id"], low["track_id"])
        self.assertEqual(first["byte_track_id"], low["byte_track_id"])
        self.assertIsNotNone(low["byte_track_id"])
        self.assertFalse(low["reportable_detection"])


if __name__ == "__main__":
    unittest.main()
