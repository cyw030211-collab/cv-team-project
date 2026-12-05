"""Compare the original pipeline with independent uncertainty/identity/Re-ID ablations."""

import argparse
import copy
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from .data import digest, load_manifest, load_observations, read_csv, read_json, write_csv
from .evaluation import accuracy, descriptive
from .legacy import run as run_legacy
from .manager import Manager, Settings

METHODS = ("Baseline", "A", "B", "C", "D")


def save_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def export(folder, rows, mapping, assignments, logs, ambiguous, duplicates, data, manifest):
    for name in ("map", "merged", "world_tracks", "wide", "zoom"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    for row in rows:
        row["sync_timestamp"] = row["timestamp"]
        row["frame_id"] = row["frame"]
        row["camera_id"] = row.get("camera", "")
        row["tracking_status"] = row["status"]
        row["x_raw_m"] = row["x_raw"]
        row["y_raw_m"] = row["y_raw"]
        row["x_filtered_m"] = row["x_m"]
        row["y_filtered_m"] = row["y_m"]
        row.setdefault("segment", 0)
        row.setdefault("is_interpolated", int(row["status"] == "interpolated"))
        row.setdefault("is_outlier", int(row["status"] == "rejected"))
    # Historical keys may have been split after a rejected binding. Final mapping
    # must agree with every exported measured row, not only the most recent alias.
    for row in rows:
        if row.get("observed") and row["local_key"]:
            previous = mapping.get(row["local_key"])
            if previous is not None and previous != row["global_id"]:
                row["original_local_key"] = row["local_key"]
                row["local_key"] = f"{row['local_key']}~g{row['global_id']}"
            mapping[row["local_key"]] = row["global_id"]
    # The compatibility alias may have changed after validating the legacy
    # overlap-recovery output. Write only after finalizing those keys.
    write_csv(folder / "map/final_tracks.csv", rows)
    map_data = dict(
        mapping=mapping,
        links=[r for r in logs if r.get("event") == "merge"],
        start_s=data["start"],
        end_s=data["end"],
        fps=data["fps"],
        zoom_offset_s=data["mapping"].get("zoom_offset_s", 0),
        sync=data["mapping"]["sync"],
        identity_algorithm="multicam_tracking",
        sync_policy=manifest.get("sync", {}),
    )
    save_json(folder / "map/global_id_mapping.json", map_data)
    save_json(folder / "map/world_calibration.json", data["calibration"])
    for name in ("field_map_config.json", "field_map.png"):
        path = manifest["source"] / "map" / name
        if path.exists():
            shutil.copy2(path, folder / "map" / name)
    write_csv(
        folder / "merged/local_id_assignments.csv",
        assignments,
        ["frame", "time_s", "camera", "local_key", "global_id", "source_frame"],
    )
    write_csv(folder / "merged/id_match_log.csv", logs, ["frame", "event"])
    write_csv(
        folder / "merged/ambiguous_matches.csv", ambiguous, ["frame", "wide", "zoom", "reason"]
    )
    write_csv(
        folder / "merged/duplicate_tracks.csv",
        duplicates,
        ["frame", "global_id", "selected", "alternative"],
    )
    for camera in manifest.get("cameras", ["wide", "zoom"]):
        source = manifest["detections"] / camera
        (folder / camera).mkdir(exist_ok=True)
        for name in (
            f"{camera}_raw_tracks.csv",
            f"{camera}_roi_used.json",
            f"{camera}_metadata.json",
        ):
            if (source / name).exists():
                shutil.copy2(source / name, folder / camera / name)
        if not (folder / camera / f"{camera}_roi_used.json").exists():
            meta = data["metadata"][camera]
            save_json(
                folder / camera / f"{camera}_roi_used.json",
                dict(
                    image_width=meta["width"],
                    image_height=meta["height"],
                    regions=[],
                    note="Unrestricted detector; pitch mask in projection",
                ),
            )
        rejected = manifest["source"] / f"world_tracks/{camera}_rejected_tracks.csv"
        if rejected.exists():
            shutil.copy2(rejected, folder / "world_tracks" / rejected.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new experiment output directory")
    manifest = load_manifest(args.manifest)
    data = load_observations(manifest)
    if ("C" in args.methods or "D" in args.methods) and not manifest.get("features"):
        parser.error("C/D require an explicitly generated OSNet feature cache")
    args.out.mkdir(parents=True)
    write_csv(args.out / "observation_audit.csv", data["audit"])
    cfg = read_json(Path(__file__).resolve().parents[1] / "config/improved_settings.json")
    summary = {}
    for method in args.methods:
        started = time.perf_counter()
        if method in ("Baseline", "A", "C"):
            rows, mapping, assignments, logs, ambiguous, duplicates = run_legacy(
                copy.deepcopy(data["legacy"]), data["start"], data["end"], data["fps"], cfg, method
            )
            settings = dict(
                legacy=True,
                metric="mahalanobis" if method == "A" else "euclidean",
                reid=method == "C",
            )
        else:
            sync = manifest.get("sync", {})
            settings = Settings(
                metric="mahalanobis" if method == "D" else "euclidean",
                reid=method == "D",
                fuse=method == "D" and manifest.get("fusion", "ci") == "ci",
                sync_status=sync.get("status", "unknown"),
                sync_sigma_s=sync.get("sigma_s"),
                allow_bounded_estimate=sync.get("allow_bounded_estimate", False),
            )
            manager = Manager(settings)
            for frame in range(data["frame_count"]):
                manager.step(data["batches"][frame], frame, data["start"] + frame / data["fps"])
            rows, mapping, assignments, logs = manager.finalize()
            keys_by_gid = {}
            for key, gid in sorted(mapping.items()):
                keys_by_gid.setdefault(gid, key)
            ambiguous = [
                dict(
                    frame=r["frame"],
                    wide=keys_by_gid.get(manager.root(r["a"]), ""),
                    zoom=keys_by_gid.get(manager.root(r["b"]), ""),
                    reason=r["reason"],
                )
                for r in logs
                if r["event"] in ("ambiguous", "sync_blocked")
            ]
            fused = {
                (r["frame"], r["global_id"]) for r in rows if "|" in r.get("source_cameras", "")
            }
            duplicates = [
                dict(
                    frame=a["frame"],
                    global_id=a["global_id"],
                    selected=a["local_key"],
                    alternative="",
                )
                for a in assignments
                if (a["frame"], a["global_id"]) in fused
            ]
            settings = asdict(settings)
        elapsed = time.perf_counter() - started
        export(
            args.out / method,
            rows,
            mapping,
            assignments,
            logs,
            ambiguous,
            duplicates,
            data,
            manifest,
        )
        result = descriptive(rows, assignments, data["frame_count"], elapsed)
        if args.labels:
            result["accuracy"] = accuracy(rows, read_csv(args.labels), assignments)
            result["accuracy_reason"] = "User-supplied complete labels"
        result["settings"] = settings
        result["source_observation_rows"] = len(data["audit"])
        result["sync_policy"] = manifest.get("sync", {})
        summary[method] = result
        save_json(args.out / method / "metrics.json", result)
        print(method, result["descriptive"], flush=True)
    save_json(
        args.out / "comparison.json",
        dict(
            dataset=manifest["name"],
            methods=summary,
            inputs=data["source_hashes"],
            frame_count=data["frame_count"],
            fps=data["fps"],
            start_s=data["start"],
            end_s=data["end"],
            manifest_sha256=digest(args.manifest),
            shared_feature_extraction=read_json(Path(manifest["features"]).with_suffix(".json"))
            if manifest.get("features")
            else None,
        ),
    )
    for path, value in data["source_hashes"].items():
        if digest(path) != value:
            raise RuntimeError("Source CSV changed during experiment")
    if args.render:
        from .render import render_comparison

        render_comparison(args.out, manifest, data)


if __name__ == "__main__":
    main()
