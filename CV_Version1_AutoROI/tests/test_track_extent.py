import io
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from auto_roi import add_track_boundary, make_rois
from field_geometry import analysis_boundary, dimensions, field_regions
from field_map import make_map, pixel
from grid_flow import Sample, detect_crossings, read_tracks, split_tracks, track_area
from roi_filter import classify


class TrackExtentTests(unittest.TestCase):
    def test_shared_limit_preserves_camera_ownership(self):
        cfg = {'running_track': {'outer_m': [[10, 10], [90, 10], [90, 90], [10, 90]]}}
        roi = [[0, 0], [50, 0], [50, 100], [0, 100]]
        wide, zoom = make_rois(roi, np.eye(3), (101, 101), (101, 101))
        for camera_roi in (wide, zoom):
            add_track_boundary(camera_roi, cfg, np.eye(3))
            self.assertFalse(classify((5, 50), camera_roi)[2])
        self.assertTrue(classify((10, 50), zoom)[2])
        self.assertFalse(classify((10, 50), wide)[2])
        self.assertTrue(classify((80, 50), wide)[2])
        self.assertFalse(classify((80, 50), zoom)[2])

    def test_map_covers_bends_in_both_orientations(self):
        cfg = dimensions()
        cal = dict(soccer_dimensions_m=[cfg['length_m'], cfg['width_m']],
                   H_wide_to_world=np.eye(3), regions=field_regions(cfg))
        boundary = analysis_boundary(cal)
        for orientation in ('landscape', 'portrait'):
            image, config = make_map(cal, 4, orientation)
            for point in boundary:
                x, y = pixel(point, config)
                self.assertTrue(0 <= x < image.shape[1] and 0 <= y < image.shape[0])
            x, y = pixel((50, -7.55), config)  # middle of lane 3, clear of lane lines
            self.assertTupleEqual(tuple(image[y, x]), (105, 135, 184))

    def test_grid_uses_polygon_and_preserves_negative_world_coordinates(self):
        boundary = np.float32([[-10, 0], [0, -10], [10, 0], [0, 10]])
        path = Mock(spec=Path)
        path.open.return_value = io.StringIO(
            'frame_id,timestamp,tracking_status,x_raw_m,y_raw_m,camera_id,local_id,global_id\n'
            '0,0.0,measured,-6,1,wide,1,1\n'
            '1,0.1,measured,-4,1,wide,1,1\n'
            '2,0.2,measured,-9,9,wide,1,1\n')
        tracks = read_tracks(path, boundary)
        self.assertEqual(len(tracks['wide', '1', '1']), 2)
        events = detect_crossings(tracks, (4,4), (5,5), .4, (-10,-10))
        self.assertEqual([(e.x_m,e.y_m,e.line,e.edge) for e in events], [(-5.,1.,1,2)])

    def test_running_track_is_kept_out_of_group_estimation(self):
        inner = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
        key = ('wide', '1', '7')
        tracks = {key: [Sample(0, 0., (5., 5.), ''), Sample(1, .1, (12., 5.), ''),
                        Sample(2, .2, (6., 5.), '')]}
        pitch, track = split_tracks(tracks, inner)
        self.assertEqual([s.frame for s in pitch[key]], [0, 2])
        self.assertEqual([s.frame for s in track[key]], [1])
        # The cut frames stop a crossing being inferred across the track visit.
        self.assertEqual(detect_crossings(pitch, (2, 1), (5, 10), .4), [])

    def test_track_area_prefers_saved_map_polygon(self):
        saved = {'boundary_m': [], 'track_inner_m': [[0, 0], [4, 0], [4, 4]]}
        self.assertEqual(track_area(saved).shape, (3, 2))
        self.assertIsNone(track_area({}))

