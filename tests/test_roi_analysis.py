"""Coordinate conversion, tracking continuity, and honest labeled/unlabeled metrics."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ROI_selecter"))
from roi_analysis import (  # noqa: E402
    BALL_CLASS_ID,
    DETECTION_COLUMNS,
    PersonTracker,
    RunMetrics,
    class_aware_nms,
    detection_row,
    infer_region,
    infer_region_components,
)


def detection(identity=1, box=(102, 203, 108, 209), class_id=0):
    return {
        "bbox": list(box),
        "conf": 0.9,
        "region": "football",
        "track_id": identity,
        "class_id": class_id,
    }


class CoordinateTests(unittest.TestCase):
    def test_original_context_keeps_heads_and_filters_by_ground_foot(self):
        polygon = np.int32([[100, 100], [150, 100], [150, 150], [100, 150]])
        original = np.full((200, 200, 3), 123, np.uint8)

        class Model:
            def predict(self, **kwargs):
                # Crop starts at (52, 52): pixels above the ROI must remain visible.
                self_shape = kwargs["source"].shape[:2]
                if self_shape != (147, 147) or kwargs["source"][10, 10, 0] != 123:
                    raise AssertionError("Original-frame context was lost")
                return [
                    SimpleNamespace(
                        boxes=SimpleNamespace(
                            xyxy=torch.tensor(
                                [[58, 28, 68, 68], [58, 18, 68, 38]], dtype=torch.float32
                            ),
                            conf=torch.tensor([0.9, 0.9]),
                            cls=torch.tensor([0, 0]),
                        )
                    )
                ]

        items, preview, _ = infer_region_components(
            Model(),
            np.zeros((52, 52, 3), np.uint8),
            "football",
            (100, 100, [polygon]),
            (200, 200),
            1.0,
            960,
            0.15,
            "cpu",
            original_frame=original,
        )
        self.assertEqual(len(items), 1)
        np.testing.assert_allclose(items[0]["bbox"], [110, 80, 120, 120])
        self.assertEqual(preview.shape[:2], (52, 52))

    def test_separated_components_keep_their_own_crop_offsets(self):
        calls = []

        class Model:
            def predict(self, **kwargs):
                calls.append(kwargs["source"].shape[:2])
                return [
                    SimpleNamespace(
                        boxes=SimpleNamespace(
                            xyxy=torch.tensor([[2, 2, 8, 8]], dtype=torch.float32),
                            conf=torch.tensor([0.9]),
                            cls=torch.tensor([0]),
                        )
                    )
                ]

        polygons = [
            np.int32([[100, 200], [110, 200], [110, 210], [100, 210]]),
            np.int32([[160, 240], [170, 240], [170, 250], [160, 250]]),
        ]
        items, preview, timing = infer_region_components(
            Model(),
            np.zeros((60, 80, 3), np.uint8),
            "track",
            (100, 200, polygons),
            (300, 300),
            1.0,
            960,
            0.15,
            "cpu",
        )
        self.assertEqual(calls, [(11, 11), (11, 11)])
        self.assertEqual(preview.shape[:2], (60, 80))
        np.testing.assert_allclose(items[0]["bbox"], [102, 202, 108, 208])
        np.testing.assert_allclose(items[1]["bbox"], [162, 242, 168, 248])
        self.assertEqual((timing["sx"], timing["sy"]), (1, 1))

    def test_noninteger_resize_maps_boxes_back_to_original_pixels(self):
        class Model:
            def predict(self, **kwargs):
                return [
                    SimpleNamespace(
                        boxes=SimpleNamespace(
                            xyxy=torch.tensor(
                                [[2 * 22 / 17, 3 * 14 / 11, 8 * 22 / 17, 9 * 14 / 11]]
                            ),
                            conf=torch.tensor([0.9]),
                            cls=torch.tensor([0]),
                        )
                    )
                ]

        polygon = np.array([[100, 200], [117, 200], [117, 211], [100, 211]], dtype=np.int32)
        items, enlarged, timing = infer_region(
            Model(),
            np.zeros((11, 17, 3), np.uint8),
            "football",
            (100, 200, [polygon]),
            (1920, 1080),
            1.3,
            1536,
            0.15,
            "cpu",
        )
        self.assertEqual(enlarged.shape[:2], (14, 22))
        np.testing.assert_allclose(items[0]["bbox"], [102, 203, 108, 209], atol=1e-5)
        self.assertNotEqual(timing["sx"], timing["sy"])


class BallDetectionTests(unittest.TestCase):
    @staticmethod
    def model(boxes, scores, classes):
        return SimpleNamespace(
            predict=lambda **kwargs: [
                SimpleNamespace(
                    boxes=SimpleNamespace(
                        xyxy=torch.tensor(boxes, dtype=torch.float32),
                        conf=torch.tensor(scores),
                        cls=torch.tensor(classes),
                    )
                )
            ]
        )

    def test_people_and_balls_have_independent_confidence_thresholds(self):
        polygon = np.array([[0, 0], [99, 0], [99, 99], [0, 99]], dtype=np.int32)
        model = self.model([[10, 10, 20, 20]] * 3, [0.2, 0.2, 0.3], [0, 32, 32])
        items, _, _ = infer_region(
            model,
            np.zeros((100, 100, 3), np.uint8),
            "football",
            (0, 0, [polygon]),
            (100, 100),
            1.0,
            960,
            0.15,
            "cpu",
            0.25,
        )
        self.assertEqual([item["class_id"] for item in items], [0, 32])

    def test_ball_uses_center_while_person_uses_foot_for_roi_filter(self):
        polygon = np.array([[0, 0], [99, 0], [99, 50], [0, 50]], dtype=np.int32)
        model = self.model([[10, 40, 20, 60]] * 2, [0.9, 0.9], [0, 32])
        items, _, _ = infer_region(
            model,
            np.zeros((100, 100, 3), np.uint8),
            "football",
            (0, 0, [polygon]),
            (100, 100),
            1.0,
            960,
            0.15,
            "cpu",
            0.25,
        )
        self.assertEqual([item["class_id"] for item in items], [32])

    def test_nms_keeps_overlapping_person_and_ball_but_removes_duplicate_balls(self):
        items = [detection(), detection(None, class_id=32), detection(None, class_id=32)]
        kept = class_aware_nms(items, 0.15, 0.5, 0.25)
        self.assertEqual(sorted(item["class_id"] for item in kept), [0, 32])

    def test_ball_threshold_can_be_lower_than_person_threshold(self):
        ball = detection(None, class_id=BALL_CLASS_ID)
        ball["conf"] = 0.2
        self.assertEqual(len(class_aware_nms([ball], 0.5, 0.5, 0.1)), 1)

    def test_ball_csv_has_class_and_center_but_no_person_foot_position(self):
        row = dict(
            zip(
                DETECTION_COLUMNS,
                detection_row(30, 30, detection(None, class_id=32), 2, 2560),
                strict=True,
            )
        )
        self.assertEqual(row["class_name"], "sports ball")
        self.assertEqual((row["center_x"], row["center_y"]), (105, 206))
        self.assertIsNone(row["foot_y"])
        self.assertIsNone(row["track_id"])


class MetricsTests(unittest.TestCase):
    def test_unlabeled_metrics_do_not_claim_recall_or_id_switches(self):
        metrics = RunMetrics()
        metrics.add(0, [detection()], 0.5, 0.2)
        metrics.add(1, [], 0.5, 0.2)
        result = metrics.summary()
        self.assertEqual(result["detected_frame_ratio"], 0.5)
        self.assertEqual(result["processing_fps"], 2)
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["gt_id_switches_consecutive_frames"])

    def test_duplicate_boxes_cannot_match_one_ground_truth_twice(self):
        metrics = RunMetrics()
        metrics.add(0, [detection(), detection(2)], 0.1, 0.05, [detection("player1")])
        result = metrics.summary()
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["fp"], 1)

    def test_id_switch_requires_persistent_ground_truth_identity(self):
        metrics = RunMetrics()
        gt = [{"id": "player1", "bbox": [102, 203, 108, 209]}]
        metrics.add(0, [detection(1)], 0.1, 0.05, gt)
        metrics.add(1, [detection(2)], 0.1, 0.05, gt)
        result = metrics.summary()
        self.assertEqual(result["gt_id_switches_consecutive_frames"], 1)
        self.assertEqual(result["adjacent_iou_id_consistency"], 0)

    def test_box_labels_without_ids_cannot_measure_id_switches(self):
        metrics = RunMetrics()
        gt = [{"bbox": [102, 203, 108, 209]}]
        metrics.add(0, [detection(1)], 0.1, 0.05, gt)
        metrics.add(1, [detection(2)], 0.1, 0.05, gt)
        self.assertIsNone(metrics.summary()["gt_id_switches_consecutive_frames"])


@unittest.skipUnless(
    importlib.util.find_spec("ultralytics"), "Optional ultralytics package is not installed"
)
class TrackingTests(unittest.TestCase):
    def test_balls_are_excluded_and_person_indices_are_mapped_back_correctly(self):
        tracker = PersonTracker(30)
        items = [detection(None, class_id=32), detection(None)]
        tracker.update(items, (1080, 1920))
        self.assertIsNone(items[0]["track_id"])
        self.assertIsNotNone(items[1]["track_id"])

    def test_same_person_keeps_id_across_short_occlusion(self):
        tracker = PersonTracker(30)
        identifiers = []
        for frame in range(8):
            items = [] if frame == 4 else [detection(None, (100 + frame, 200, 120 + frame, 250))]
            tracker.update(items, (1080, 1920))
            if items:
                self.assertIsNotNone(items[0]["track_id"])
                identifiers.append(items[0]["track_id"])
        self.assertEqual(len(set(identifiers)), 1)


if __name__ == "__main__":
    unittest.main()
