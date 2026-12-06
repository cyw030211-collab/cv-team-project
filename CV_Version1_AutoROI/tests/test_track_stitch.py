import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from improved_tracks import stitch

OPTIONS = {'gap_s': 1.5, 'gate_m': 1.0, 'gate_m_per_s': 1.2}


def fragment(key, t0, x0, y, n=10, fps=20, speed=1.5):
    return [dict(key=key, camera='wide', t=t0 + i / fps, x=x0 + speed * i / fps, y=y, team='Unknown', hsv_hist='')
            for i in range(n)]


class TrackStitchTests(unittest.TestCase):
    def test_runner_split_by_a_detector_miss_keeps_one_id(self):
        # 50 m along the near straight, inside the running-track ring.
        a = fragment('wide_1', 0., 50., -8.)
        b = fragment('wide_2', 0.45 + .8, 50. + 1.5 * 1.25, -8.)  # 0.8 s gap, same pace
        chain, records = stitch(a + b, .45, 2., OPTIONS)
        self.assertEqual(chain['wide_2'], 'wide_1')
        self.assertEqual(records[0]['method'], 'track_gap')

    def test_far_jump_and_pitch_are_not_joined(self):
        a = fragment('wide_1', 0., 50., -8.)
        far = fragment('wide_2', 1.25, 60., -8.)  # 10 m away after 0.8 s
        chain, _ = stitch(a + far, .45, 2., OPTIONS)
        self.assertEqual(chain['wide_2'], 'wide_2')
        # The same gap on the pitch keeps the stricter general rule.
        a = fragment('wide_1', 0., 50., 30.)
        b = fragment('wide_2', 1.25, 50. + 1.5 * 1.25, 30.)
        chain, _ = stitch(a + b, .45, 2., OPTIONS)
        self.assertEqual(chain['wide_2'], 'wide_2')

    def test_disabled_without_options(self):
        a = fragment('wide_1', 0., 50., -8.)
        b = fragment('wide_2', 1.25, 50. + 1.5 * 1.25, -8.)
        chain, _ = stitch(a + b, .45, 2.)
        self.assertEqual(chain['wide_2'], 'wide_2')


if __name__ == '__main__':
    unittest.main()
