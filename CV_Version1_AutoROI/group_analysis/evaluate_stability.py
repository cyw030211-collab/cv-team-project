"""Run the four policies on identical real and labelled inputs."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import re

import cv2

from activity import decisions,evaluate,key_for
from activity_reporting import windows_csv
from activity_scenarios import CASES,fixture,score
from activity_stability import VARIANTS,policy_for
from analysis import analyze
from dataset import load_dataset,load_json,resolve_zones
from run import csv_write
from stability_reporting import render_comparison,render_timeline
from visualize import MovementMap


def observed_partition(series,views):
    if len(series)!=len(views):
        raise ValueError("Timeline mismatch")
    counts = 0
    for item,people in zip(series,views):
        allocated = [o for g in (item["groups"] | item.get("candidates",{})).values() for o in g]
        allocated.extend(item["individual"])
        allocated.extend(item["uncertain"])
        if Counter(map(key_for,allocated)) != Counter(map(key_for,people)):
            raise ValueError(f'Observation mismatch at frame {item["frame"]}')
        counts += len(people)
    return counts


def active_confirmed(item):
    states = item.get("group_states")
    return {k:people for k,people in item["groups"].items()
            if (states[k] if states is not None else item["status"])=="confirmed"}


def state_metrics(series,start_s=0):
    frames=[x for x in series if x["time_s"]>=start_s]
    events=Counter(e["event"] for e in series[-1]["events"])
    held=partial=local_slots=total_slots=0
    raw_switches=0
    previous={}
    for item in frames:
        unknown=item["decision"]=="indeterminate"
        confirmed=active_confirmed(item)
        held+=unknown
        partial+=int(unknown and bool(confirmed))
        total_slots+=len(confirmed)
        if unknown:
            local_slots+=len(confirmed)
        current={key_for(o):name for name,group in confirmed.items() for o in group}
        raw_switches+=sum(current[k]!=previous[k] for k in current.keys() & previous)
        previous=current
    return dict(frames=len(frames),held_frames=held,held_fraction=held/len(frames),
                partial_confirmed_frames=partial,partial_fraction=partial/len(frames),
                partial_among_held_fraction=partial/held if held else None,
                partial_group_frame_slots=local_slots,confirmed_group_frame_slots=total_slots,
                adjacent_confirmed_key_switches=raw_switches,created=events["created"],
                disappeared=events["disappeared"],split_events=events["split"],merge_events=events["merge"])


def event_metrics(case,events):
    expected={"split":(19.,46.),"merge":(46.,63.)} if case=="actual_split_merge" else {}
    metrics={}
    for kind in ("split","merge"):
        observed=[e["time_s"] for e in events if e["event"]==kind]
        interval=expected.get(kind)
        matching=[t for t in observed if interval and interval[0]<=t<interval[1]]
        match=matching[0] if matching else None
        metrics[f"false_{kind}_events"]=len(observed)-int(match is not None)
        metrics[f"{kind}_delay_s"]=match-interval[0] if match is not None else None
        metrics[f"{kind}_missed"]=bool(interval and match is None)
    return metrics


def run_synthetic(cfg,settings):
    scores,events = [],[]
    for case in CASES:
        data,views,zone,truth,layouts = fixture(case)
        for variant in VARIANTS:
            run=list(decisions(data,views,zone,cfg,policy_for(variant,settings)))
            kept=observed_partition(run,views)
            tail=run[-1]["events"]
            scores.append(dict(scenario=case,variant=variant,**score(run,truth,layouts),
                               **state_metrics(run,start_s=10),**event_metrics(case,tail),
                               source_observations=kept,preserved_observations=kept))
            events.extend(dict(scenario=case,variant=variant,**e) for e in tail)
        print(f"Labelled scenario checked: {case}",flush=True)
    return scores,events


def normalized_frames(result,variant):
    for row,item in zip(result["activity_frames"],result["activity_detail"]):
        confirmed=active_confirmed(item)
        record=dict(variant=variant,**row)
        record.update(confirmed_members=";".join(f'{key}:'+' '.join(str(o.global_id) for o in people)
                                                for key,people in confirmed.items()),
                      temporary_groups=len(item["groups"])-len(confirmed),
                      unconfirmed_candidates=len(item.get("candidates",{})),
                      candidate_members=row.get("candidate_members",""),group_states=row.get("group_states",""))
        yield record


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name",default="group_activity_stability_01")
    parser.add_argument("--display",choices=("hull","ellipse","grid"),default="hull")
    parser.add_argument("--reference-run",type=Path,
                        help="Existing baseline run with activity_per_frame.csv for an optional replay check")
    args=parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",args.run_name):
        parser.error("Use a new simple run name")
    module=Path(__file__).resolve().parent
    project=module.parent
    output=project/"runs"/args.run_name
    if output.exists():
        parser.error(f"Output exists: {output}")
    cv2.setNumThreads(2)
    source=project/"output/improved"
    protected=[module/"activity_settings.json",module/"activity_stability_settings.json",module/"zones.json",
               *(source/"map"/name for name in ("final_tracks.csv","world_calibration.json","global_id_mapping.json",
                                               "field_map.png","field_map_config.json")),
               source/"merged/ambiguous_matches.csv",source/"merged/duplicate_tracks.csv"]
    reference=None
    if args.reference_run:
        reference=args.reference_run/"activity_per_frame.csv"
        if not reference.is_file():
            parser.error(f"Missing reference CSV: {reference}")
        protected.append(reference)
    before={p:sha(p) for p in protected}
    settings=load_json(module/"activity_stability_settings.json")
    cfg=load_json(module/"activity_settings.json")
    config=load_json(module/"zones.json")
    data=load_dataset(source)
    zones=resolve_zones(config,data["calibration"])
    baseline=analyze(data,zones,config["analysis"])
    views=[v["assigned"].get("soccer",[]) for v in baseline["views"]]
    results={}
    actual,frames,updates,events=[],[],[],[]
    for variant in VARIANTS:
        result=evaluate(data,zones,baseline,config["analysis"],cfg,policy_for(variant,settings))
        results[variant]=result
        items=result["activity_detail"]
        n=observed_partition(items,views)
        actual.append(dict(variant=variant,**state_metrics(items),source_observations=n,preserved_observations=n))
        frames.extend(normalized_frames(result,variant))
        updates.extend(dict(variant=variant,**w) for w in windows_csv(result["windows"]))
        events.extend(dict(variant=variant,**e) for e in result["events"])
        print(f"Actual data checked: {variant}",flush=True)

    if reference is not None:
        with reference.open(encoding="utf-8-sig",newline="") as file:
            stored=list(csv.DictReader(file))
        replay=results["activity"]["activity_frames"]
        if len(replay)!=len(stored) or not all(
            all(str(value)==original.get(key) for key,value in row.items()) for row,original in zip(replay,stored)
        ):
            raise ValueError("Original activity decisions differ from the archived run")

    output.mkdir(parents=True)
    csv_write(output/"real_frames.csv",frames)
    for row in updates:
        row.setdefault("maintenance_evidence","")
    csv_write(output/"real_windows.csv",updates)
    csv_write(output/"real_metrics.csv",actual)
    csv_write(output/"real_events.csv",events,("variant","time_s","event","from_ids","to_ids","reason"))
    synthetic,synthetic_events=run_synthetic(cfg,settings)
    csv_write(output/"synthetic_metrics.csv",synthetic)
    csv_write(output/"synthetic_events.csv",synthetic_events,
              ("scenario","variant","time_s","event","from_ids","to_ids","reason"))
    with (output/"settings_used.json").open("x",encoding="utf-8") as stream:
        json.dump(dict(activity=cfg,stability=settings),stream,indent=2)
    render_timeline(output,results)
    display=MovementMap(data,zones)
    render_comparison(output,display,results,data["fps"],config["analysis"]["grid_m"],args.display)
    if any(sha(p)!=digest for p,digest in before.items()):
        raise RuntimeError("Input or archived result changed")
    print(output,flush=True)


if __name__=="__main__":
    main()
