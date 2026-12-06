import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from detector import make_outside_roi_enhancer, track_frame


class DetectorContrastTests(unittest.TestCase):
    def test_only_exterior_is_enhanced_in_the_model_input(self):
        frame = np.random.default_rng(4).integers(15,90,(64,96,3),dtype=np.uint8)
        original = frame.copy()
        polygon = [[9,30],[32,9],[68,13],[83,44],[13,52]]
        roi = {'regions':[{'name':'zoom_owned','mode':'exclude','polygon':polygon}]}
        enhance = make_outside_roi_enhancer(roi,frame.shape,{'gamma':.85})
        settings = dict(clahe=True,imgsz=1280,conf=.15,iou=.7,tracker='bytetrack.yaml')
        model = Mock()
        model.track.return_value = [object()]
        track_frame(model,frame,settings,enhance)
        actual = model.track.call_args.args[0]
        mask = np.zeros(frame.shape[:2],np.uint8)
        cv2.fillPoly(mask,[np.array(polygon,np.int32)],255)
        np.testing.assert_array_equal(frame,original)
        np.testing.assert_array_equal(actual[mask!=0],frame[mask!=0])
        self.assertTrue(np.any(actual[mask==0]!=frame[mask==0]))

    def test_missing_exclusion_does_not_create_a_whole_frame_enhancer(self):
        for roi in (None,{'regions':[]},{'regions':[{'name':'zoom_owned','mode':'include'}]}):
            self.assertIsNone(make_outside_roi_enhancer(roi,(64,96,3),{}))
