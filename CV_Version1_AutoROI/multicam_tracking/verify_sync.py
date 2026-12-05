"""Fit a camera clock from explicitly labelled common video events, not track matches."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import digest, read_csv


def fit_events(events):
    if not events:
        raise ValueError("At least one labelled common event is required")
    wide = np.array([float(e["wide_s"]) for e in events])
    zoom = np.array([float(e["zoom_s"]) for e in events])
    sigma = np.array([float(e["uncertainty_s"]) for e in events])
    if not np.isfinite([wide, zoom, sigma]).all() or np.any(sigma <= 0):
        raise ValueError("Finite event timestamps and positive uncertainties required")
    drift = len(events) >= 2 and np.ptp(zoom) >= 5
    scale, offset = np.polyfit(zoom, wide, 1) if drift else (1.0, np.mean(wide - zoom))
    if scale <= 0 or abs(scale - 1) > 0.005:
        raise ValueError("Clock scale outside supported 0.5% drift bound; review events")
    residuals = wide - (scale * zoom + offset)
    uncertainty = float(np.sqrt(np.mean(sigma**2) + np.mean(residuals**2)))
    valid = bool(np.all(abs(residuals) <= np.maximum(0.05, 2 * sigma)) and uncertainty <= 0.08)
    return dict(
        scale=float(scale),
        offset_s=float(offset),
        verified_by_event=valid,
        drift_estimated=drift,
        event_residuals_s=residuals.tolist(),
        sigma_s=uncertainty,
        source="explicit_labelled_common_events",
        events=events,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--wide", type=Path, required=True)
    parser.add_argument("--zoom", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new sync output")
    result = fit_events(read_csv(args.events))
    result["videos"] = {
        camera: dict(path=str(path.resolve()), sha256=digest(path))
        for camera, path in [("wide", args.wide), ("zoom", args.zoom)]
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
