from pathlib import Path
from types import SimpleNamespace

import pytest

from baseline_bridge import load_json
from soccer_context import PitchContext, validate_context_settings
from track_motion import classify_track_rows

ROOT = Path(__file__).parents[1]
CFG = load_json(ROOT / "settings.json")
CONTEXT = load_json(ROOT / "soccer_context_settings.json")


def feature(gid, x, y=20.0, vx=1.0, vy=0.0, stopped=False, runner=False):
    return dict(
        global_id=gid,
        segment_key=f"{gid}:0:0",
        x_m=x,
        y_m=y,
        valid=True,
        history_s=7.0,
        mean_speed_mps=0.0 if stopped else abs(vx) + abs(vy),
        vx_mps=0.0 if stopped else vx,
        vy_mps=vy,
        run_fraction=1.0 if runner else 0.0,
        speed_cv=0.1,
        straightness=1.0 if runner else 0.4,
    )


def item(features, names=None, relations=()):
    names = names or {"candidate-01": list(features)}
    groups = {
        name: [SimpleNamespace(global_id=k[0], segment=k[1]) for k in keys]
        for name, keys in names.items()
    }
    return dict(
        groups={},
        candidates=groups,
        windows=[dict(time_s=0.0, maintenance={"relations": list(relations)})],
    )


def example():
    return {
        (1, 0): feature(1, 20),
        (2, 0): feature(2, 28, vx=-1),
        (3, 0): feature(3, 24, y=26, stopped=True),
    }


def advance(policy, f, snapshot=None, start=0.0, end=2.0):
    for i in range(round((end - start) * 10) + 1):
        result = policy.update(start + i * 0.1, snapshot or item(f), f)
    return result


def test_soccer_context_needs_no_ball_and_keeps_a_stopped_player():
    f = example()
    policy = PitchContext(CONTEXT, CFG)
    assert policy.update(0.0, item(f), f)[0] == {}
    groups, _ = advance(policy, f, start=0.1)
    assert len(groups) == 1
    assert {m["global_id"] for members in groups.values() for m in members} == {1, 2, 3}
    assert policy.evidence["game_count_estimate"] == 1


@pytest.mark.parametrize("kind", ["stationary", "parallel_runners", "outside"])
def test_position_alone_and_parallel_flow_are_insufficient(kind):
    f = {(i, 0): feature(i, 20 + i * 5) for i in range(1, 4)}
    for value in f.values():
        if kind == "stationary":
            value.update(mean_speed_mps=0.0, vx_mps=0.0)
        elif kind == "parallel_runners":
            value.update(run_fraction=1.0, vx_mps=3.0, mean_speed_mps=3.0, straightness=1.0)
        else:
            value["y_m"] = -10.0
    policy = PitchContext(CONTEXT, CFG)
    policy.update(0.0, item(f), f)
    assert policy.update(3.0, item(f), f)[0] == {}


@pytest.mark.parametrize("relation,expected", [("unresolved", None), ("independent", 2)])
def test_two_components_are_two_games_only_with_separation_evidence(relation, expected):
    f = example()
    f.update({(i + 3, 0): feature(i + 3, 70 + i * 4, vx=(-1) ** i) for i in range(1, 4)})
    names = {"candidate-01": [(1, 0), (2, 0), (3, 0)], "candidate-02": [(4, 0), (5, 0), (6, 0)]}
    rel = dict(
        left_candidate=1, right_candidate=2, left_group=None, right_group=None, state=relation
    )
    policy = PitchContext(CONTEXT, CFG)
    assert len(advance(policy, f, item(f, names, [rel]))[0]) == 2
    assert policy.evidence["game_count_estimate"] == expected
    assert policy.evidence["game_count_max"] == 2


def test_no_future_separation_and_no_duplicate_ownership_during_component_change():
    f = example()
    policy = PitchContext(CONTEXT, CFG)
    first = item(f)
    first["windows"].append(dict(time_s=100.0, maintenance={"relations": []}))
    assert len(advance(policy, f, first)[0]) == 1
    f.update({(i, 0): feature(i, 25 + i * 2) for i in (4, 5, 6, 7)})
    changed = item(f, {"candidate-02": [(1, 0), (2, 0), (4, 0), (5, 0), (6, 0), (7, 0)]})
    groups, _ = advance(policy, f, changed, start=2.1, end=4.1)
    keys = [m["segment_key"] for members in groups.values() for m in members]
    assert len(keys) == len(set(keys))
    assert len(keys) >= 3


def test_hypothesis_expires_without_inventing_observations():
    f = example()
    policy = PitchContext(CONTEXT, CFG)
    advance(policy, f)
    assert policy.update(6.0, dict(groups={}, candidates={}, windows=[]), {})[0] == {}
    assert policy.events[-1]["event"] == "hypothesis_expired"


def test_track_walk_run_and_stationary_are_actions_without_soccer_groups():
    rows = []
    for frame in range(31):
        for key, speed in (("wide_1", 1.0), ("wide_2", 3.0), ("wide_3", 0.0)):
            rows.append(
                dict(
                    camera="wide",
                    local_key=key,
                    time_s=frame * 0.1,
                    x_m=frame * 0.1 * speed,
                    y_m=-10.0,
                    approximate_region="track",
                    within_analysis_time=True,
                )
            )
    result = classify_track_rows(rows, CFG)
    latest = {r["local_key"]: r for r in result[-3:]}
    assert latest["wide_1"]["track_action"] == "walking"
    assert latest["wide_2"]["track_action"] == "running"
    assert latest["wide_3"]["track_action"] == "stationary"


def test_context_configuration_is_validated():
    with pytest.raises(ValueError):
        validate_context_settings(dict(CONTEXT, min_people=1))


def test_opposite_running_directions_do_not_split_a_new_soccer_component():
    f = {
        (1, 0): feature(1, 20, vx=3.0, runner=True),
        (2, 0): feature(2, 30, vx=-3.0, runner=True),
        (3, 0): feature(3, 25, y=27, stopped=True),
    }
    policy = PitchContext(CONTEXT, CFG)
    groups, _ = advance(policy, f)
    assert len(groups) == 1 and len(next(iter(groups.values()))) == 3


def test_walking_on_pitch_is_an_action_not_automatically_a_walking_activity():
    from baseline_bridge import Observation
    from engine import analyze_variant

    data = dict(
        start=0.0,
        end=7.0,
        fps=10.0,
        ambiguity={},
        mapping={"sync": {"verified_by_event": True}},
        observed={},
    )
    reference = []
    for i in range(71):
        t = i / 10
        xy = (10 + t, 20.0)
        o = Observation(1, 0, "wide", "wide_1", xy, xy, 0.2)
        data["observed"][i] = {1: o}
        reference.append(
            dict(
                frame=i,
                time_s=t,
                groups={},
                candidates={},
                events=[],
                windows=[],
                reason="individual",
                status="provisional",
            )
        )
    result = analyze_variant(data, reference, CFG, "D", soccer_context=CONTEXT)
    assert result["people"][-1]["action"] == "walking"
    assert result["people"][-1]["activity"] == "unknown"


def test_pending_birth_does_not_turn_missing_evidence_into_confirmation():
    f = example()
    policy = PitchContext(CONTEXT, CFG)
    policy.update(0.0, item(f), f)
    assert policy.update(2.0, dict(groups={}, candidates={}, windows=[]), f)[0] == {}
    assert policy.update(2.1, item(f), f)[0] == {}
    for i in range(1, 22):
        groups, _ = policy.update(2.1 + i * 0.1, item(f), f)
    assert len(groups) == 1
