from pathlib import Path

import pytest
from dataset import Observation, load_json, resolve_zones

from baseline_bridge import contains
from evaluation import classification_metrics
from movement import Movement
from scenarios import CASES, run_case
from spatial import occupancy, shapes

CFG = load_json(Path(__file__).parents[1] / "settings.json")


@pytest.fixture(scope="module", params=CASES)
def scenario(request):
    data, reference, truth, results = run_case(request.param, CFG, ("D",))
    return request.param, data, reference, truth, results["D"][0], results["D"][1]


def test_ten_scenarios_preserve_source_rows_and_ids(scenario):
    case, data, reference, truth, result, metric = scenario
    source = {
        (frame, o.global_id, o.segment)
        for frame, values in data["observed"].items()
        for o in values.values()
    }
    output = {(r["frame"], r["global_id"], r["source_segment"]) for r in result["people"]}
    assert output == source
    assert len(result["people"]) == len(source)
    assert metric["macro_f1"] >= 0.85, (case, metric)
    if case in ("same_speed_soccer_runner", "passing_bystander"):
        runner = [r for r in result["people"] if r["global_id"] == 100 and r["time_s"] >= 12]
        assert all(r["cluster_id"] is None and r["activity"] == "running" for r in runner)
        assert metric["pair_f1"] == 1.0
    elif case == "opposite_soccer_directions":
        assert metric["pair_f1"] == 1.0
        assert len({r["cluster_id"] for r in result["groups"]}) == 1
    elif case == "stopped_soccer_player":
        stopped = [r for r in result["people"] if r["global_id"] == 1 and 19 <= r["time_s"] <= 20.4]
        assert all(
            r["action"] == "stationary" and r["activity"] == "soccer" and r["cluster_id"]
            for r in stopped
        )
    elif case == "missing_ball":
        missing = [r for r in result["ball_rows"] if 20 <= r["time_s"] < 20.4]
        assert all(not r["observed"] for r in missing)
        assert all(r["activity"] == "soccer" for r in result["people"] if 20 <= r["time_s"] < 20.4)
    elif case == "two_soccer_groups":
        assert len({r["cluster_id"] for r in result["groups"]}) == 2
        assert metric["pair_precision"] == 1.0
    elif case == "split_merge":
        assert {"split", "merge"} <= {e["event"] for e in result["events"]}
        assert metric["split_delay_s"] >= 0 and metric["merge_delay_s"] >= 0
    elif case == "global_id_switch":
        assert any(r["global_id"] == 101 and r["source_segment"] == 1 for r in result["people"])
        assert all(r["global_id"] != 1 for r in result["people"] if r["time_s"] >= 20)
    elif case == "independent_same_direction_runners":
        assert all(r["cluster_id"] is None for r in result["people"] if r["time_s"] >= 12)
        assert any(r["motion_pattern_id"] for r in result["people"])
    elif case == "stationary_individuals":
        assert all(
            r["activity"] == "individual_dwell" for r in result["people"] if r["time_s"] >= 12
        )


def test_grid_does_not_fill_track_interior_and_person_seconds_reconcile():
    people = [
        dict(
            frame=i,
            global_id=1,
            source_segment=0,
            segment_key="1:0:0",
            valid=True,
            x_m=xy[0],
            y_m=xy[1],
            activity="running",
            cluster_id=None,
        )
        for i, xy in enumerate(((0.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0)))
    ]
    ticks = [dict(frame=i, time_s=float(i), sample_s=1.0) for i in range(4)]
    zones = resolve_zones(
        {
            "zones": [
                {
                    "id": "track",
                    "kind": "track",
                    "polygon": None,
                    "observations_validated": False,
                    "source": "missing_geometry",
                }
            ]
        },
        {},
    )
    grid, region, overlap, _ = occupancy(
        dict(people=people, timeline=ticks), CFG, {}, zones, contains
    )
    assert len(grid) == 4
    assert (4.0, 4.0) not in {(r["x_min_m"], r["y_min_m"]) for r in grid}
    assert sum(r["person_s"] for r in grid) == 4.0
    assert region[0]["available"] is False and region[0]["person_s"] is None


def test_unsynchronized_camera_change_and_source_ambiguity_reset_history():
    def person(camera="wide"):
        return Observation(1, 0, camera, camera + "_1", (2.0, 2.0), (2.0, 2.0), 0.2)

    movement = Movement(CFG, False)
    movement.update(0.0, [person()])
    r = movement.update(0.1, [person("zoom")])[(1, 0)]
    assert r["continuous_segment"] == 1 and r["speed_mps"] is None
    r = movement.update(0.2, [person("zoom")], {1})[(1, 0)]
    assert not r["valid"] and r["quality_reason"] == "unresolved_source_identity"


def test_evaluation_uses_labels_and_reports_confusion():
    result = classification_metrics(
        ["soccer", "soccer", "running"], ["soccer", "unknown", "running"]
    )
    soccer = next(r for r in result["per_class"] if r["label"] == "soccer")
    assert soccer["precision"] == 1.0 and soccer["recall"] == 0.5
    assert soccer["f1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        classification_metrics(["soccer"], [])


def test_degenerate_spatial_shapes_do_not_invent_area():
    assert shapes([(1.0, 1.0)]) == (0.0, None)
    assert shapes([(1.0, 1.0)] * 3) == (0.0, None)
    assert shapes([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]) == (0.0, None)


def test_overlap_keeps_two_activities_and_counts_time_once_per_activity_cell():
    rows = [
        dict(frame=0, segment_key=str(i), valid=True, x_m=1.0, y_m=1.0, activity=a, cluster_id=None)
        for i, a in enumerate(("running", "walking", "walking"))
    ]
    tick = dict(frame=0, time_s=0.0, sample_s=0.5)
    grid, _, overlap, _ = occupancy(dict(people=rows, timeline=[tick]), CFG, {}, {}, contains)
    assert sum(r["person_s"] for r in grid) == 1.5
    assert sum(r["occupied_s"] for r in grid) == 1.0
    assert len(grid) == 2
    assert overlap[0]["same_cell_area_time_m2_s"] == 2.0
