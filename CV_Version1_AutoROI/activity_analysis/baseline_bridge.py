"""Read-only adapter for the unmodified team module snapshot."""

import sys
from pathlib import Path

SNAPSHOT = Path(__file__).with_name("baseline_snapshot")
sys.path.insert(0, str(SNAPSHOT))

from activity import decisions  # noqa: E402
from activity_scenarios import fixture as topology_fixture  # noqa: E402
from activity_stability import policy_for  # noqa: E402
from analysis import analyze  # noqa: E402
from dataset import Observation, contains, load_dataset, load_json, resolve_zones  # noqa: E402

__all__ = [
    "SNAPSHOT",
    "Observation",
    "contains",
    "decisions",
    "load_json",
    "load_source",
    "policy_for",
    "reference_series",
    "topology_fixture",
]


def load_source(source, zone_path=None):
    data = load_dataset(Path(source))
    config = load_json(zone_path or SNAPSHOT / "zones.json")
    zones = resolve_zones(config, data["calibration"])
    return data, zones, config


def reference_series(data, zones, config, *, combined=True):
    base = analyze(data, zones, config["analysis"])
    pitch = [v["assigned"].get("soccer", []) for v in base["views"]]
    cfg = load_json(SNAPSHOT / "activity_settings.json")
    result = list(
        decisions(data, pitch, zones["soccer"], cfg, policy_for("combined") if combined else None)
    )
    return base, result
