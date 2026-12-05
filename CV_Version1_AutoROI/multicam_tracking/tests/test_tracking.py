from collections import defaultdict

import numpy as np
import pytest
from multicam_tracking.evaluation import accuracy
from multicam_tracking.manager import Manager, Observation, Settings
from multicam_tracking.numerics import MotionFilter, intersection, mapped_covariance
from multicam_tracking.scenarios import NAMES, scenario
from multicam_tracking.verify_sync import fit_events


def execute(name, settings=None):
    batches, truth, _ = scenario(name)
    manager = Manager(settings or Settings(sync_status="verified"))
    for frame in range(100):
        manager.step(batches[frame], frame, frame / 10)
    rows, mapping, assignments, logs = manager.finalize()
    return rows, mapping, assignments, logs, truth


@pytest.mark.parametrize("name", NAMES)
def test_all_required_scenarios_preserve_observations_and_exclusivity(name):
    settings = Settings(sync_status="unknown" if name == "time_coordinate_error" else "verified")
    rows, mapping, assignments, logs, truth = execute(name, settings)
    batches, _, _ = scenario(name)
    assert len(assignments) == sum(map(len, batches.values()))
    assert len({(r["frame"], r["global_id"]) for r in rows}) == len(rows)
    occupied = defaultdict(list)
    for row in assignments:
        occupied[row["frame"], row["global_id"], row["camera"]].append(row["local_key"])
    assert all(len(values) == 1 for values in occupied.values())
    assert all(mapping[r["local_key"]] == r["global_id"] for r in rows)
    assert all(np.isfinite([r["x_m"], r["y_m"]]).all() for r in rows)
    assert accuracy(rows, truth, assignments)["false_merge_rate"] == 0


def test_simultaneous_same_person_has_one_final_id():
    rows, _, _, logs, _ = execute("same_person")
    assert len({r["global_id"] for r in rows}) == 1
    assert any(r["event"] == "merge" for r in logs)


def test_handoff_reuses_global_identity_without_drawing_missing_people():
    rows, _, assignments, _, _ = execute("handoff")
    assert len({r["global_id"] for r in rows}) == 1
    assert len(assignments) == 100


def test_unknown_time_alignment_blocks_cross_camera_merge():
    rows, _, _, logs, _ = execute("same_person", Settings(sync_status="unknown"))
    assert len({r["global_id"] for r in rows}) == 2
    assert not any(r["event"] == "merge" for r in logs)


def test_bounded_estimate_requires_explicit_opt_in_and_finite_small_uncertainty():
    assert not Settings(sync_status="bounded_estimate", sync_sigma_s=0.02).cross_allowed()
    assert Settings(
        sync_status="bounded_estimate", sync_sigma_s=0.02, allow_bounded_estimate=True
    ).cross_allowed()
    assert not Settings(
        sync_status="bounded_estimate", sync_sigma_s=0.5, allow_bounded_estimate=True
    ).cross_allowed()


def test_camera_drop_does_not_create_new_identity():
    rows, _, _, _, _ = execute("camera_dropout")
    assert len({r["global_id"] for r in rows}) == 1


def test_local_id_churn_joins_complementary_views_to_persistent_identity():
    rows, _, assignments, _, truth = execute("local_id_churn")
    assert accuracy(rows, truth, assignments)["id_switches"] == 0
    assert len({r["global_id"] for r in rows}) == 1


def test_same_color_crossing_does_not_merge_distinct_people():
    rows, _, assignments, _, truth = execute("crossing")
    assert accuracy(rows, truth, assignments)["false_merge_rate"] == 0
    assert all(
        len({a["truth_id"] for a in assignments if a["frame"] == f and a["global_id"] == g}) == 1
        for f, g in {(r["frame"], r["global_id"]) for r in rows}
    )


def test_spurious_births_remain_auditable_and_tentative():
    rows, _, assignments, _, _ = execute("birth_spam")
    ghosts = {r["global_id"] for r in assignments if "ghost" in r["local_key"]}
    assert len(ghosts) == 10
    assert all(r["status"] == "tentative" for r in rows if r["global_id"] in ghosts)


def test_covariance_intersection_does_not_halve_correlated_noise():
    R = np.diag([0.25, 0.5])
    xy, cov = intersection([(np.zeros(2), R), (np.zeros(2), R)])
    assert np.allclose(cov, R)
    assert np.allclose(xy, 0)


def test_projective_uncertainty_is_anisotropic_and_finite():
    H = np.array([[0.1, 0.03, 1], [0.01, 0.2, 2], [0, 0.001, 1]])
    xy, R = mapped_covariance(H, (200, 300), (2, 4), 0.2)
    assert np.linalg.eigvalsh(R).min() > 0
    assert not np.isclose(R[0, 0], R[1, 1])
    with pytest.raises(ValueError):
        mapped_covariance(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]]), (2, 3), (2, 2), 0.2)


def test_expired_or_rejected_binding_gets_a_new_compatibility_key():
    manager = Manager(Settings(sync_status="verified"))
    for f, x in enumerate([0, 0.1, 0.2, 20, 20.1, 20.2]):
        manager.step(
            [Observation("a", "a_1", f / 10, np.array([x, 0]), np.eye(2) * 0.04)], f, f / 10
        )
    rows, mapping, _, _ = manager.finalize()
    assert len(mapping) == 2
    assert all(mapping[r["local_key"]] == r["global_id"] for r in rows)


def test_isolated_bad_footpoint_is_audited_without_new_global_id():
    manager = Manager(Settings(sync_status="verified"))
    for frame, x in enumerate([0, 0.1, 0.2, 20, 0.4, 0.5]):
        manager.step(
            [Observation("a", "a_1", frame / 10, np.array([x, 0]), np.eye(2) * 0.04)],
            frame,
            frame / 10,
        )
    rows, _, assignments, logs = manager.finalize()
    assert len({r["global_id"] for r in rows}) == 1
    assert len(assignments) == 6
    assert sum(r.get("status") == "rejected" for r in assignments) == 1
    assert any(r["event"] == "rejected_measurement" for r in logs)


def test_variable_dt_filter_and_time_monotonicity():
    kf = MotionFilter(np.zeros(2), np.eye(2), 0)
    for t in (0.01, 0.1, 0.7, 1.4):
        kf.predict(t)
        kf.update(np.array([t, 0]), np.eye(2) * 0.04)
        assert np.linalg.eigvalsh(kf.P).min() > 0
    with pytest.raises(ValueError):
        kf.predict(1)


def test_idf1_counts_unmatched_detections():
    gt = [dict(frame=0, gt_id="p", x_m=0, y_m=0)]
    rows = [dict(frame=0, global_id=1, x_m=0, y_m=0), dict(frame=0, global_id=2, x_m=0, y_m=0)]
    value = accuracy(rows, gt)
    assert value["idf1"] == pytest.approx(2 / 3)
    assert value["duplicate_rate"] == 1


def test_independently_labelled_clock_events_and_drift():
    proof = fit_events(
        [dict(wide_s=t * 1.001 + 0.25, zoom_s=t, uncertainty_s=0.02) for t in (1, 10, 20)]
    )
    assert proof["verified_by_event"]
    assert proof["scale"] == pytest.approx(1.001)
    assert proof["offset_s"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        fit_events([])


def test_inconsistent_clock_events_are_not_verified():
    with pytest.raises(ValueError):
        fit_events([dict(wide_s=w, zoom_s=z, uncertainty_s=0.02) for w, z in [(1, 1), (15, 10)]])


def test_three_cameras_merge_without_same_camera_collisions():
    manager = Manager(Settings(sync_status="verified"))
    for frame in range(15):
        observations = [
            Observation(
                c, c + "_1", frame / 10, np.array([10 + frame * 0.05, 20]), np.eye(2) * 0.04
            )
            for c in ("front", "back", "side")
        ]
        manager.step(observations, frame, frame / 10)
    rows, _, assignments, _ = manager.finalize()
    assert len({r["global_id"] for r in rows}) == 1
    assert len(assignments) == 45
