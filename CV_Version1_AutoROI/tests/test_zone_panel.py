import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from field_geometry import basketball_markings, dimensions, field_regions, track_lane_lines, zone_of
from zone_panel import ZonePanel, count_zones, people_in


class ZonePanelTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dimensions()
        self.zones = {k: np.asarray(v, np.float32) for k, v in field_regions(self.cfg).items()}

    def test_each_area_is_counted_once(self):
        court = self.cfg['basketball_court']
        centre = np.mean([court['min_m'], court['max_m']], axis=0)
        points = [((50, 34), 1), (tuple(centre), 1), ((50, -8), 1), ((-5, 10), 1), ((300, 300), 2)]
        self.assertEqual([zone_of(xy, self.zones) for xy, _ in points],
                         ['soccer', 'basketball', 'track', 'other', 'other'])
        counts = count_zones(points, self.zones)
        self.assertEqual(dict(counts), {'soccer': 1, 'basketball': 1, 'track': 1, 'other': 3})

    def test_overlap_marker_counts_every_person(self):
        self.assertEqual(people_in({'overlap_ids': '(116, 209)'}), 2)
        self.assertEqual(people_in({'overlap_ids': (1, 2, 3)}), 3)
        self.assertEqual(people_in({'overlap_ids': ''}), 1)
        self.assertEqual(people_in({}), 1)

    def test_lanes_and_court_markings_stay_in_their_areas(self):
        lanes = list(track_lane_lines(self.cfg['running_track']))
        self.assertEqual(len(lanes), self.cfg['running_track']['lanes'] - 1)
        for point in lanes[3][:-1]:
            self.assertEqual(zone_of(point, self.zones), 'track')
        court = self.cfg['basketball_court']
        for shape in basketball_markings(court):
            shape = np.asarray(shape)
            self.assertTrue((shape >= np.subtract(court['min_m'], 1e-6)).all())
            self.assertTrue((shape <= np.add(court['max_m'], 1e-6)).all())

    def test_panel_size_is_fixed(self):
        panel = ZonePanel(400)
        image = panel.render({'soccer': 3, 'basketball': 0, 'track': 12, 'other': 1})
        self.assertEqual(image.shape, (400, panel.width, 3))


if __name__ == '__main__':
    unittest.main()
