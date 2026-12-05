from pathlib import Path

import numpy as np
import pytest
from dataset import load_json

from ball import BallObservation, Possession, detect_candidates, load_balls, project_candidate
from detect_ball import CandidateTracker

CFG = load_json(Path(__file__).parents[1] / "settings.json")


def features():
    return {
        (1, 0): dict(valid=True, x_m=0.0, y_m=0.0, segment_key="1:0:0", camera="wide"),
        (2, 0): dict(valid=True, x_m=5.0, y_m=0.0, segment_key="2:0:0", camera="wide"),
    }


def ball(t, x=0.0, bid="A", camera="wide", valid=True):
    return BallObservation(t, bid, x, 0.0, camera, 0.95, valid)


def test_confirmation_missing_expiry_and_no_fabricated_contacts():
    model = Possession(CFG)
    for i in range(5):
        model.update(i * 0.1, [ball(i * 0.1)], features(), True)
    assert model.rows[-1]["owner_key"] == "1:0:0"
    count = len(model.contacts)
    model.update(0.5, [], features(), True)
    assert model.rows[-1]["held"] and len(model.contacts) == count
    model.update(1.1, [], features(), True)
    assert model.rows[-1]["owner_key"] is None
    assert not model.evidence({"1:0:0", "2:0:0"})["supported"]


def test_multiple_transfers_are_required_and_missing_resets_candidate():
    model = Possession(CFG)
    for i in range(35):
        t = i * 0.1
        x = 0.0 if i < 10 or i >= 20 else 5.0
        model.update(t, [ball(t, x)], features(), True)
        if i == 15:
            assert not model.evidence({"1:0:0", "2:0:0"})["supported"]
    assert model.evidence({"1:0:0", "2:0:0"})["supported"]
    model = Possession(CFG)
    model.update(0.0, [ball(0.0)], features(), True)
    model.update(0.1, [], features(), True)
    model.update(0.2, [ball(0.2)], features(), True)
    model.update(0.3, [ball(0.3)], features(), True)
    assert model.rows[-1]["owner_key"] is None


def test_unvalidated_ground_unsynced_camera_and_nearest_tie_abstain():
    for camera, valid in (("zoom", True), ("wide", False)):
        model = Possession(CFG)
        for i in range(8):
            t = i * 0.1
            model.update(t, [ball(t, camera=camera, valid=valid)], features(), False)
        assert not model.contacts
    model = Possession(CFG)
    tied = features()
    tied[(2, 0)]["x_m"] = 3.0
    for i in range(8):
        t = i * 0.1
        model.update(t, [ball(t, x=1.5)], tied, True)
    assert not model.contacts
    assert model.rows[-1]["status"] == "ambiguous_nearest_person"


def test_distinct_balls_cannot_combine_one_transfer_each():
    model = Possession(CFG)
    for i in range(18):
        t = i * 0.1
        model.update(
            t, [ball(t, x=0.0 if i < 9 else 5.0, bid=b) for b in ("A", "B")], features(), True
        )
    assert not model.evidence({"1:0:0", "2:0:0"})["supported"]


def test_detector_boundary_projection_and_csv_validation(tmp_path):
    assert project_candidate((2.0, 3.0), np.diag([2.0, 2.0, 1.0])) == (4.0, 6.0, False)
    candidates = detect_candidates(None, lambda _: [(2.0, 3.0, 0.9)], np.eye(3))
    assert candidates[0]["ground_validated"] is False
    path = tmp_path / "balls.csv"
    path.write_text(
        "time_s,ball_id,x_m,y_m,camera,confidence,ground_validated\n0,A,1,2,wide,.9,1\n",
        encoding="utf-8",
    )
    assert len(load_balls(path)) == 1
    path.write_text(
        "time_s,ball_id,x_m,y_m,camera,confidence,ground_validated\n0,A,nan,2,wide,.9,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_balls(path)


def test_candidate_tracklets_do_not_invent_missing_samples_or_join_gaps():
    tracker = CandidateTracker()
    first = tracker.update(0.0, [(100.0, 100.0)])
    assert tracker.update(0.1, [(101.0, 100.0)]) == first
    assert tracker.update(0.2, []) == []
    assert tracker.update(0.3, [(102.0, 100.0)]) != first
    assert tracker.update(2.0, [(102.0, 100.0)]) != first
