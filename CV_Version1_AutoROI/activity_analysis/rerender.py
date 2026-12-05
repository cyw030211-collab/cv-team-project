"""Render existing analysis CSVs on the team's stadium map without reclassifying."""

import argparse
import csv
import json
from pathlib import Path

from baseline_bridge import load_source
from spatial import COLORS, Renderer, save_image


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    audit = json.loads((args.run / "comparison.json").read_text(encoding="utf-8"))
    data, zones, _ = load_source(Path(audit["input_source"]))
    renderer = Renderer(data, zones, layout_path=args.layout)
    args.out.mkdir(parents=True, exist_ok=False)
    for variant in audit["ablations"]:
        source, dest = args.run / variant, args.out / variant
        dest.mkdir()
        grid = rows(source / "occupancy.csv")
        for row in grid:
            for key in ("x_min_m", "y_min_m", "cell_size_m", "person_s"):
                row[key] = float(row[key])
        save_image(
            dest / "activity_map.png",
            renderer.render_grid(grid, f"{variant} | ACTIVITY ON THE STADIUM MAP"),
        )
        if variant != "D":
            continue
        save_image(
            dest / "density_heatmap.png",
            renderer.render_grid(grid, "OBSERVED SPACE USE | ID seconds", heat=True),
        )
        for activity in COLORS:
            save_image(
                dest / f"{activity}_map.png",
                renderer.render_grid(
                    [r for r in grid if r["activity"] == activity], f"STADIUM MAP | {activity}"
                ),
            )
        if not args.no_video:
            people, timeline = rows(source / "people.csv"), rows(source / "timeline.csv")
            for row in people:
                row["frame"], row["global_id"] = int(row["frame"]), int(row["global_id"])
                row["x_m"], row["y_m"] = float(row["x_m"]), float(row["y_m"])
                row["valid"] = row["valid"].lower() == "true"
            for row in timeline:
                row["frame"], row["time_s"] = int(row["frame"]), float(row["time_s"])
                row["observed_ids"] = int(row["observed_ids"])
            renderer.video(
                dict(people=people, timeline=timeline),
                dest / "activity_top_view.mp4",
                data,
                audit["settings"]["grid_m"],
            )
    report = dict(
        analysis_run=str(args.run.resolve()),
        background="saved_stadium_layout",
        layout=renderer.stadium.layout,
        reclassified=False,
        positions_changed=False,
        analysis_zones_changed=False,
        width=renderer.width,
        height=renderer.height,
        facility_usage=(
            "Track/courts are displayed; their activity usage "
            "is unverified in this Wide/Zoom analysis."
        ),
    )
    (args.out / "rendering.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.out)


if __name__ == "__main__":
    main()
