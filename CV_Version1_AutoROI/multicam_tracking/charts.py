"""Export standard Matplotlib figures and tables, distinguishing labels from proxies."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import read_csv, read_json, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    methods = ["Baseline", "A", "B", "C", "D"]
    synth = read_json(args.root / "synthetic_release/metrics.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#73818c", "#d89b3b", "#35998b", "#8774b5", "#d46666"]
    means = [np.mean([r["idf1"] for r in synth if r["method"] == m]) for m in methods]
    switches = [sum(r["id_switches"] for r in synth if r["method"] == m) for m in methods]
    axes[0].bar(methods, means, color=colors)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Mean IDF1")
    axes[1].bar(methods, switches, color=colors)
    axes[1].set_ylabel("Total ID switches")
    fig.suptitle("Labelled synthetic scenarios only: 9 cases x 3 seeds")
    fig.tight_layout()
    fig.savefig(args.out / "synthetic_metrics.png", dpi=180)
    fig.savefig(args.out / "synthetic_metrics.svg")
    plt.close(fig)
    table = []
    runs = {}
    for name in ("test_last", "version1", "test_last_bounded"):
        comparison = read_json(args.root / f"{name}_release/comparison.json")
        runs[name] = comparison
        for m, value in comparison["methods"].items():
            table.append(dict(dataset=name, method=m, **value["descriptive"], **value["accuracy"]))
    write_csv(args.out / "real_observations.csv", table)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for col, name in enumerate(runs):
        values = runs[name]["methods"]
        axes[0, col].bar(
            methods, [values[m]["descriptive"]["assigned_ids"] for m in methods], color=colors
        )
        axes[0, col].set_title(name)
        axes[0, col].set_ylabel("Assigned IDs (not real people)")
        axes[1, col].bar(
            methods, [values[m]["descriptive"]["mean_visible_ids"] for m in methods], color=colors
        )
        axes[1, col].set_ylabel("Mean visible output IDs")
    fig.suptitle("Real data: descriptive statistics; real accuracy is unavailable")
    fig.tight_layout()
    fig.savefig(args.out / "real_observations.png", dpi=180)
    fig.savefig(args.out / "real_observations.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, name in zip(axes, ("test_last", "version1"), strict=True):
        comparison = runs[name]
        for method, color in [("Baseline", colors[0]), ("D", colors[4])]:
            values = read_csv(args.root / f"{name}_release" / method / "map/final_tracks.csv")
            counts = np.zeros(comparison["frame_count"])
            for row in values:
                if row["status"] in ("measured", "tentative"):
                    counts[int(row["frame"])] += 1
            axis.plot(
                np.arange(len(counts)) / comparison["fps"], counts, label=method, color=color, lw=1
            )
        axis.set_title(name)
        axis.set_xlabel("Common video time (s)")
        axis.set_ylabel("Visible IDs")
        axis.legend()
    fig.tight_layout()
    fig.savefig(args.out / "count_timeline.png", dpi=180)
    fig.savefig(args.out / "count_timeline.svg")
    plt.close(fig)
    ci = read_csv(args.root / "test_last_bounded_release/D/map/final_tracks.csv")
    best = read_csv(args.root / "test_last_bounded_best_release/D/map/final_tracks.csv")
    by_key = {(r["frame"], r["global_id"]): r for r in best}
    deltas = []
    for row in ci:
        other = by_key.get((row["frame"], row["global_id"]))
        if other:
            deltas.append(
                float(
                    np.hypot(
                        float(row["x_m"]) - float(other["x_m"]),
                        float(row["y_m"]) - float(other["y_m"]),
                    )
                )
            )
    summary = dict(
        synthetic=dict(
            mean_idf1=dict(zip(methods, means, strict=True)),
            total_id_switches=dict(zip(methods, switches, strict=True)),
            maximum_false_merge_rate=max(r["false_merge_rate"] or 0 for r in synth),
        ),
        real=runs,
        position_fusion_sensitivity=dict(
            common_rows=len(deltas),
            rms_disagreement_m=float(np.sqrt(np.mean(np.square(deltas)))) if deltas else None,
            interpretation="CI versus best-camera disagreement, not ground-truth position error",
        ),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("CHARTS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
