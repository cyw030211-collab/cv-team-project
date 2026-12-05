import pytest

from engine import inherit_membership


@pytest.mark.parametrize("kind", ["split", "merge"])
def test_confirmed_topology_preserves_trust_for_existing_source_segments(kind):
    known = {("old", "1:0:0"): 9.9}
    since = {}
    event = dict(event=kind, time_s=10.0, from_ids="old", to_ids="new")
    inherit_membership(10.0, [event], known, since, 3.0, 3.0)
    assert known["new", "1:0:0"] == 9.9
    assert since["new", "1:0:0"] == (7.0, 10.0)
    assert ("new", "101:1:0") not in known


@pytest.mark.parametrize(
    "event_time,kind,parent",
    [(11.0, "split", "old"), (10.0, "created", "old"), (10.0, "split", "unrelated")],
)
def test_future_birth_and_unrelated_events_do_not_inherit(event_time, kind, parent):
    known = {("old", "1:0:0"): 9.9}
    event = dict(event=kind, time_s=event_time, from_ids=parent, to_ids="new")
    inherit_membership(10.0, [event], known, {}, 3.0, 3.0)
    assert ("new", "1:0:0") not in known
