import numpy as np

from spatial import Renderer
from stadium_background import StadiumBackground, capsule


def test_full_stadium_keeps_track_and_both_courts_without_validating_usage():
    data = {"calibration": {"soccer_dimensions_m": [100, 68]}}
    zones = {"track": dict(available=False, contour=None)}
    renderer = Renderer(data, zones)
    image = renderer.canvas("Test")
    assert image.shape == (1040, 1440, 3)
    for x, y in ((-13, 30), (112, 30), (50, -10)):
        px, py = renderer.point((x, y))
        assert 0 <= px < renderer.width and 0 <= py < renderer.height
        assert not np.array_equal(image[py, px], [31, 36, 31])
    assert zones["track"]["available"] is False


def test_saved_layout_is_preserved_and_world_coordinates_use_one_metric_scale():
    background = StadiumBackground({"soccer_dimensions_m": [100, 68]})
    assert background.layout["basketball"] == [[-21, -5, 16, 52], [104.5, 120.4, 19.5, 48.3]]
    assert background.layout["track"]["lanes"] == 8
    a = np.array(background.point((0, 0)))
    b = np.array(background.point((10, 0)))
    c = np.array(background.point((0, 10)))
    assert abs(np.linalg.norm(b - a) - np.linalg.norm(c - a)) <= 1
    outer = capsule(background.layout["track"], [48, 48])
    np.testing.assert_allclose(outer.min(axis=0), [-34, -14], atol=0.02)
    np.testing.assert_allclose(outer.max(axis=0), [136, 82], atol=0.02)
