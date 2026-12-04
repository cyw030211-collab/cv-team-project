"""Evaluate labelled synthetic trajectories and unlabelled archived activity runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from activity import decisions, key_for
from activity_scenarios import CASES, fixture, run_case
from analysis import analyze
from dataset import load_dataset, load_json, resolve_zones
from run import csv_write


PROFILES = {
    "default": {},
    "short_window": {"window_s": 6},
    "short_persistence": {"separation_s": 2.5, "topology_confirm_s": 1, "merge_confirm_s": 2},
    "narrow_proximity": {"proximity_m": 12, "region_distance_m": 22},
}


def evaluate_profiles(data,zones,base,cfg):
    pitch = [view["assigned"].get("soccer",[]) for view in base["views"]]
    synthetic_rows, real_rows, timelines, events = [],[],[],[]
    for profile,overrides in PROFILES.items():
        settings = dict(cfg,**overrides)
        print(f"Evaluating {profile}",flush=True)
        for case in CASES:
            items,improved,baseline = run_case(case,settings)
            for method,record in (("activity",improved),("baseline",baseline)):
                event_counts = Counter(e["event"] for e in items[-1]["events"]) if method=="activity" else Counter()
                synthetic_rows.append(dict(profile=profile,case=case,method=method,**record,
                                           splits=event_counts["split"],merges=event_counts["merge"]))
            if profile=="default":
                _,_,_,truth,layouts = fixture(case)
                for item,labels,layout in zip(items,truth,layouts):
                    predicted={labels[key_for(o)][0]:name for name,people in item["groups"].items() for o in people}
                    timelines.append(dict(case=case,frame=item["frame"],time_s=item["time_s"],true_layout=layout,
                                          predicted_layout=item["decision"],reason=item["reason"],
                                          scored=item["time_s"]>=10,
                                          confirmed_groups=len(item["groups"]) if item["status"]=="confirmed" else 0,
                                          truth=json.dumps({physical:g for physical,g in labels.values()}),
                                          displayed=json.dumps(predicted)))
                events.extend(dict(case=case,**e) for e in items[-1]["events"])
        actual = list(decisions(data,pitch,zones["soccer"],settings))
        actual_events = Counter(e["event"] for e in actual[-1]["events"])
        labels = Counter(item["decision"] for item in actual)
        real_rows.append(dict(profile=profile,frames=len(actual),indeterminate=labels["indeterminate"],
                              whole_pitch=labels["whole_pitch"],split_halves=labels["split_halves"],
                              one_half=labels["one_half"],multiple_regions=labels["multiple_regions"],
                              confirmed_multiple_frames=sum(item["status"]=="confirmed" and len(item["groups"])>1
                                                            for item in actual),
                              displayed_groups_peak=max(len(item["groups"]) for item in actual),
                              groups_created=actual_events["created"],splits=actual_events["split"],merges=actual_events["merge"],
                              reasons=json.dumps(Counter(item["reason"] for item in actual))))
    return synthetic_rows,real_rows,timelines,events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name",default="group_activity_validation_01")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",args.run_name):
        parser.error("Use a new simple run name")
    module=Path(__file__).resolve().parent
    project=module.parent
    output=project/"runs"/args.run_name
    if output.exists():
        parser.error(f"Output already exists: {output}")
    config=load_json(module/"zones.json")
    cfg=load_json(module/"activity_settings.json")
    data=load_dataset(project/"output/improved")
    zones=resolve_zones(config,data["calibration"])
    base=analyze(data,zones,config["analysis"])
    synthetic,actual,timeline,events=evaluate_profiles(data,zones,base,cfg)
    output.mkdir(parents=True)
    csv_write(output/"synthetic_metrics.csv",synthetic)
    csv_write(output/"synthetic_default_timeline.csv",timeline)
    csv_write(output/"synthetic_default_events.csv",events,("case","time_s","event","from_ids","to_ids","reason"))
    csv_write(output/"unlabelled_real_parameter_sweep.csv",actual)
    (output/"parameter_profiles.json").write_text(json.dumps(
        {k:dict(cfg,**v) for k,v in PROFILES.items()},indent=2)+"\n",encoding="utf-8")
    print(output,flush=True)


if __name__ == "__main__":
    main()
