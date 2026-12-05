"""Analyze saved observations without running the team tracking pipeline."""
import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from analysis import analyze
from activity import baseline_frames, evaluate, stability
from activity_reporting import render_activity, windows_csv
from activity_stability import VARIANTS, policy_for
from dataset import audit_sources, contains, load_dataset, load_json, resolve_zones
from visualize import MovementMap, render_courts, render_heatmap, render_videos, source_review


def csv_write(path, records, columns=()):
    with path.open("x",encoding="utf-8-sig",newline="") as handle:
        fields = list(records[0]) if records else list(columns)
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def summarize(data, zones, result, options):
    summaries = []
    for zone, info in zones.items():
        samples = [r for r in result["zones"] if r["zone"] == zone]
        summary = dict(zone=zone,available=info["available"],evidence=info["source"],
                       observed_person_s_nominal=None,person_s_conditional_min=None,
                       observed_time_s=None,peak_observed_ids=None,positive_grid_cells=None,
                       both_half_state_counts=None)
        if info["available"]:
            summary.update(
                observed_person_s_nominal=sum(r["sample_s"] * r["observed_ids"] for r in samples),
                person_s_conditional_min=sum(r["sample_s"] * r["conditional_min"] for r in samples),
                observed_time_s=sum(r["sample_s"] for r in samples if r["observed_ids"]),
                peak_observed_ids=max(r["observed_ids"] for r in samples),
                positive_grid_cells=sum(z == zone and count > 0 for (z,_,_),count in result["heat_people"].items()),
            )
        if info["kind"] == "court":
            summary["both_half_state_counts"] = dict(Counter(
                r["court_state"] for r in result["courts"] if r["zone"] == zone))
        summaries.append(summary)
    all_observed = [o for frame in data["observed"].values() for o in frame.values()]
    soccer = zones.get("soccer")
    checks = dict(result["checks"])
    if soccer and soccer["available"]:
        checks["raw_outside_pitch"] = sum(not contains(soccer,o.raw_xy) for o in all_observed)
        checks["filtered_outside_pitch"] = sum(not contains(soccer,o.xy) for o in all_observed)
        checks["raw_vs_filtered_zone_disagreement"] = sum(
            contains(soccer,o.raw_xy) != contains(soccer,o.xy) for o in all_observed)
    checks["measured_reconciliation"] = sum(
        (r["observed_ids"] or 0) for r in result["zones"]) + sum(len(v["unassigned"]) for v in result["views"])
    if checks["measured_reconciliation"] != len(all_observed):
        raise ValueError("Measured observations were lost or counted twice")
    studies = result["clusters"]
    if studies:
        checks["hull_area_m2_median"] = float(np.median([r["hull_m2"] for r in studies]))
        checks["hull_area_m2_max"] = max(r["hull_m2"] for r in studies)
        checks["recent_grid_area_m2_median"] = float(np.median([r["recent_grid_m2"] for r in studies]))
        checks["hull_larger_than_recent_grid_frames"] = sum(r["hull_m2"] > r["recent_grid_m2"] for r in studies)
    checks["nominal_grid_person_s"] = sum(result["heat_people"].values())
    recorded_dedup = data["recorded_duplicates"]
    checks["upstream_duplicate_selection_rows"] = len(recorded_dedup)
    return {
        "timeline": {"start_s":data["start"],"end_s":data["end"],"fps":data["fps"],
                     "frames":data["frame_count"],"saved_sync":data["mapping"]["sync"]},
        "source_status_rows":data["states"],"valid_measured_rows":len(all_observed),
        "invalid_observations":data["invalid_observations"],
        "untimed_duplicate_candidates_excluded":data["untimed_candidates"],
        "zone_summaries":summaries,"cluster_id_count":len(result["tracks"]),
        "checks":checks,"analysis_parameters":options,"source_audit":audit_sources(data),
        "resolved_zone_geometry":{key: {"polygon":zone["contour"].tolist() if zone["contour"] is not None else None,
                                    "holes":[h.tolist() for h in zone["hole_contours"]],
                                    "left":zone["left"] if zone["kind"]=="court" else None,
                                    "right":zone["right"] if zone["kind"]=="court" else None}
                                  for key,zone in zones.items()},
    }


def write_results(out,data,result,summary,options):
    csv_write(out/"zones_per_frame.csv",result["zones"])
    cluster_fields = ("frame","time_s","zone","cluster_id","observed_ids","conditional_min")
    if "activity_frames" in result:
        cluster_fields += ("hull_m2","ellipse_m2","current_grid_m2","recent_grid_m2","global_ids","group_status")
    csv_write(out/"clusters_per_frame.csv",result["clusters"],cluster_fields)
    csv_write(out/"basketball_per_frame.csv",result["courts"],("frame","time_s","zone","court_state","court_reason"))
    csv_write(out/"zone_summary.csv",[dict(row,both_half_state_counts=json.dumps(row["both_half_state_counts"])
                                          if row["both_half_state_counts"] is not None else None)
                                     for row in summary["zone_summaries"]])
    csv_write(out/"cluster_lifetimes.csv",[
        dict(zone=zone,cluster_id=key,first_s=t.first_s,last_s=t.last_s,observed_s=t.observed_s,
             span_s=min(data["end"],t.last_s+1/data["fps"])-t.first_s,frames=t.frames,max_observed_ids=t.max_people)
        for key,(zone,t) in result["tracks"].items()],("zone","cluster_id","first_s","last_s","observed_s"))
    size = options["grid_m"]
    csv_write(out/"occupancy_grid.csv",[
        dict(zone=zone,x_min_m=x*size,y_min_m=y*size,cell_size_m=size,person_s=value,
             occupied_s=result["heat_occupied"][zone,x,y])
        for (zone,x,y),value in sorted(result["heat_people"].items()) if value>0],
        ("zone","x_min_m","y_min_m","cell_size_m","person_s","occupied_s"))


def run_activity(out, data, zones, baseline, options, activities, display, mode, method, policy=None):
    result = evaluate(data,zones,baseline,options,activities,policy)
    summary = summarize(data,zones,result,options)
    summary["activity"] = dict(settings=activities, display=method, **stability(result))
    if policy is not None:
        summary["activity"]["maintenance_policy"] = asdict(policy)
    out.mkdir(parents=True)
    write_results(out,data,result,summary,options)
    csv_write(out/"activity_per_frame.csv",result["activity_frames"])
    csv_write(out/"activity_events.csv",result["events"],("time_s","event","from_ids","to_ids","reason"))
    csv_write(out/"activity_evidence.csv",windows_csv(result["windows"]),
              ("frame","time_s","decision","reason","proposed_layout","proposal_reason"))
    compare = mode == "compare"
    if compare:
        baseline_out = out/"baseline"
        baseline_out.mkdir()
        write_results(baseline_out,data,baseline,summarize(data,zones,baseline,options),options)
        csv_write(baseline_out/"baseline_per_frame.csv",list(baseline_frames(baseline,data["fps"],data["start"])))
    render_activity(display,result,baseline,data["fps"],options["grid_m"],out,method,compare,data["start"])
    render_heatmap(display,result,out,options)
    render_courts(display,result,out)
    with (out/"analysis_summary.json").open("x",encoding="utf-8") as stream:
        json.dump(summary,stream,ensure_ascii=False,indent=2)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name",default="group_analysis_01")
    parser.add_argument("--source",type=Path,help="Optional compatible tracking output directory")
    parser.add_argument("--out",type=Path,help="Optional new output directory")
    parser.add_argument("--config",type=Path)
    parser.add_argument("--mode",choices=("baseline","activity","compare"),default="baseline")
    parser.add_argument("--activity-config",type=Path)
    parser.add_argument("--stability",choices=VARIANTS,default="activity")
    parser.add_argument("--stability-config",type=Path)
    parser.add_argument("--display",choices=("hull","ellipse","grid"),default="hull",
                        help="Activity mode representation; compare normally uses hull on both sides.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",args.run_name):
        parser.error("Use letters, digits, hyphens and underscores in --run-name")
    module = Path(__file__).resolve().parent
    project = module.parent
    out = args.out if args.out is not None else project/"runs"/args.run_name
    if out.exists():
        parser.error(f"Output already exists: {out}")
    cv2.setNumThreads(2)
    config = load_json(args.config or module/"zones.json")
    data = load_dataset(args.source if args.source is not None else project/"output/improved")
    zones = resolve_zones(config,data["calibration"])
    result = analyze(data,zones,config["analysis"])
    if args.mode != "baseline":
        settings = load_json(args.activity_config or module/"activity_settings.json")
        display = MovementMap(data,zones)
        policy = policy_for(args.stability,load_json(args.stability_config))
        summary = run_activity(out,data,zones,result,config["analysis"],settings,display,args.mode,args.display,policy)
        print(out)
        print(f"Analyzed {data['frame_count']} frames; {summary['valid_measured_rows']} measured rows")
        return
    summary = summarize(data,zones,result,config["analysis"])
    out.mkdir(parents=True)
    write_results(out,data,result,summary,config["analysis"])
    display = MovementMap(data,zones)
    render_videos(display,result,data,config["analysis"],out)
    render_heatmap(display,result,out,config["analysis"])
    render_courts(display,result,out)
    summary["source_review"] = source_review(project,data,result,config["analysis"],display,out)
    with (out/"analysis_summary.json").open("x",encoding="utf-8") as stream:
        json.dump(summary,stream,ensure_ascii=False,indent=2)
        stream.write("\n")
    print(out)
    print(f"Analyzed {data['frame_count']} frames; {summary['valid_measured_rows']} measured rows")


if __name__ == "__main__":
    main()
