from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from dataset import Observation, load_json

from movement import Movement, fit_velocity, interval_velocity, validate_settings
from patterns import quick_shift

CFG = load_json(Path(__file__).parents[1] / "settings.json")


def person(gid=1, x=0.0, y=0.0, segment=0, camera="wide"):
    return Observation(gid, segment, camera, f"{camera}_{gid}", (x, y), (x, y), 0.2)


def test_velocity_units_irregular_times_and_constant_speed():
    t = np.array([0, 0.11, 0.32, 0.8, 1.0])
    xy = np.column_stack((3 * t + 4, -2 * t + 6))
    v, residual = fit_velocity(t, xy)
    np.testing.assert_allclose(v, [3, -2], atol=1e-10)
    np.testing.assert_allclose(interval_velocity(t, xy), [3, -2])
    assert residual < 1e-10


def test_ls_reduces_seeded_position_noise_vs_frame_difference():
    rng = np.random.default_rng(17)
    t = np.arange(101) * 0.05
    xy = np.column_stack((3 * t, np.zeros(len(t)))) + rng.normal(0, 0.12, (len(t), 2))
    single, fitted = [], []
    for i in range(20, len(t)):
        single.append(np.linalg.norm((xy[i] - xy[i - 1]) / 0.05 - [3, 0]))
        v, _ = fit_velocity(t[i - 20 : i + 1], xy[i - 20 : i + 1])
        fitted.append(np.linalg.norm(v - [3, 0]))
    assert np.mean(fitted) < np.mean(single) * 0.2


def test_gaps_jumps_source_segments_and_ids_do_not_bridge():
    model = Movement(CFG)
    a = model.update(0, [person()])[(1, 0)]
    b = model.update(0.1, [person(x=0.3)])[(1, 0)]
    assert b["distance_m"] == pytest.approx(0.3)
    c = model.update(1.0, [person(x=3.0)])[(1, 0)]
    assert c["continuous_segment"] != a["continuous_segment"]
    assert c["distance_m"] == 0 and c["speed_mps"] is None
    d = model.update(1.1, [person(x=90.0)])[(1, 0)]
    assert d["quality_reason"] == "gap_or_identity_discontinuity"
    assert d["speed_mps"] is None
    e = model.update(1.2, [person(gid=101, x=90.0), person(x=90.0, segment=1)])
    assert e[101, 0]["history_s"] == 0 and e[1, 1]["distance_m"] == 0


def test_uncertain_observation_is_preserved_but_not_used_for_features():
    model = Movement(CFG)
    model.update(0.0, [person()])
    r = model.update(0.1, [replace(person(x=4.0), uncertainty_m=10.0)])[(1, 0)]
    assert r["global_id"] == 1 and not r["valid"] and r["speed_mps"] is None


def test_causal_prefix_unchanged_by_future_and_timestamp_validation():
    first, second = Movement(CFG), Movement(CFG)
    prefix = []
    for i in range(10):
        p = [person(x=i * 0.3)]
        prefix.append(first.update(i * 0.1, p))
        assert prefix[-1] == second.update(i * 0.1, p)
    second.update(1.0, [person(x=90.0)])
    assert prefix[-1][1, 0]["x_m"] == pytest.approx(2.7)
    with pytest.raises(ValueError):
        first.update(0.9, [])


def test_pattern_normalization_stationary_ties_and_opposite_directions():
    x = [[0, 0, 3, 0], [1, 0, 3, 0], [0, 0, -3, 0], [1, 0, -3, 0]]
    assert quick_shift(x, 5, 1.5) == [[0, 1], [2, 3]]
    assert quick_shift([[0, 0, 0, 0]] * 3, 5, 1.5) == [[0, 1, 2]]
    assert quick_shift([], 5, 1.5) == []
    assert quick_shift(x, 5, 1.5) == quick_shift(x, 5, 1.5)


def test_settings_reject_nan_and_invalid_scales():
    for changed in (
        dict(CFG, grid_m=0),
        dict(CFG, run_mps=float("nan")),
        dict(CFG, min_activity_s=20),
        dict(CFG, running_fraction=2),
    ):
        with pytest.raises(ValueError):
            validate_settings(changed)
