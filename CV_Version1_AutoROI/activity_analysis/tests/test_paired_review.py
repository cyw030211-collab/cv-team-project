import cv2
import numpy as np
import pytest

from paired_context import layout_region, read_csv, write_csv
from paired_review import SequentialVideo, dashed_polygon
from stadium_background import StadiumBackground


@pytest.mark.parametrize(
    "xy,expected",
    [
        ((-13.0, 30.0), "basketball_1"),
        ((112.0, 30.0), "basketball_2"),
        ((50.0, -10.0), "track"),
        ((50.0, 34.0), "outside_saved_facilities"),
    ],
)
def test_display_region_is_only_a_saved_layout_association(xy, expected):
    layout = StadiumBackground({}).layout
    assert layout_region(*xy, layout) == expected


def test_review_decodes_original_source_frames_in_order(tmp_path):
    path = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 32))
    assert writer.isOpened()
    for i in range(6):
        writer.write(np.full((32, 32, 3), i * 35, np.uint8))
    writer.release()
    reader = SequentialVideo(path)
    try:
        assert reader.frame(0).mean() < 5
        assert reader.frame(3).mean() == pytest.approx(105, abs=5)
        assert reader.frame(3).mean() == pytest.approx(105, abs=5)
        with pytest.raises(ValueError):
            reader.frame(2)
        assert reader.frame(5).mean() == pytest.approx(175, abs=5)
        with pytest.raises(ValueError):
            reader.frame(6)
    finally:
        reader.close()


def test_candidate_outline_does_not_fill_unobserved_area_and_csv_does_not_overwrite(tmp_path):
    image = np.zeros((60, 60, 3), np.uint8)
    dashed_polygon(image, [(5, 5), (55, 5), (30, 55)], (255, 255, 255))
    assert image[25, 30].sum() == 0
    assert image.sum() > 0
    path = tmp_path / "outside.csv"
    write_csv(path, [{"local_key": "wide_1", "activity": "unknown"}], ["local_key", "activity"])
    assert read_csv(path)[0]["activity"] == "unknown"
    with pytest.raises(FileExistsError):
        write_csv(path, [], ["local_key", "activity"])


def test_unconfirmed_components_are_exported_without_becoming_confirmed_groups():
    from baseline_bridge import SNAPSHOT, Observation, load_json
    from engine import analyze_variant

    cfg = load_json(SNAPSHOT.parent / "settings.json")
    people = [
        Observation(i, 0, "wide", f"wide_{i}", (20.0 + i, 20.0), (20.0 + i, 20.0), 0.2)
        for i in range(1, 4)
    ]
    data = dict(
        start=0.0,
        end=0.1,
        fps=10.0,
        ambiguity={},
        mapping={"sync": {"verified_by_event": False}},
        observed={0: {o.global_id: o for o in people}},
    )
    reference = [
        dict(
            frame=0,
            time_s=0.0,
            groups={},
            candidates={"candidate-01": people},
            reason="separation_or_exchange_unresolved",
            status="provisional",
            events=[],
        )
    ]
    result = analyze_variant(data, reference, cfg, "D")
    assert result["groups"] == []
    assert result["candidate_groups"][0]["status"] == "unconfirmed_spatial_component"
    assert all(
        r["cluster_id"] is None and r["candidate_cluster_id"] == "candidate-01"
        for r in result["people"]
    )
