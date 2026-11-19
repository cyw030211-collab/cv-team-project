"""Coordinate conversion, tracking continuity, and honest labeled/unlabeled metrics."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ROI_selecter"))
from roi_analysis import PersonTracker, RunMetrics, infer_region  # noqa: E402


def detection(identity=1, box=(102, 203, 108, 209)):
    return {"bbox": list(box), "conf": 0.9, "region": "football", "track_id": identity}


class CoordinateTests(unittest.TestCase):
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
