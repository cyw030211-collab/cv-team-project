"""Deterministic labelled trajectories for activity-layout and identity evaluation."""
from collections import Counter
from itertools import combinations
import math

import numpy as np

from activity import decisions, key_for
from dataset import Observation


CASES = {
    "whole_pitch": 38,
    "split_halves": 36,
    "transient_split": 38,
    "one_half": 34,
    "three_regions": 36,
    "brief_proximity": 36,
    "misses_and_id_churn": 38,
    "actual_split_merge": 62,
}


def ramp(t,start,end):
    return max(0.,min(1.,(t-start)/(end-start)))


def compact(index,t,center):
    angle = 2*math.pi*(index%6)/6 + .19*t + .11*math.sin(t*.6+index)
    radius = 4.0 + 1.5*(index%2)
    return center[0]+radius*math.cos(angle),center[1]+radius*math.sin(angle)


def full_pitch(index,t):
    x = 50+27*math.sin(.40*t + .04*(index%7))+(index%7-3)*5.7
    y = 18+(index%4)*9+2*math.sin(.35*t+index*.23)
    return x,y


def place(case,index,t):
    side = index//6
    if case == "whole_pitch":
        return full_pitch(index,t),"A"
    if case == "transient_split":
        weight = ramp(t,19,20.5)-ramp(t,22,23.5)
        normal = full_pitch(index,t)
        diverted = compact(index,t,((24 if side==0 else 76),29))
        return tuple((1-weight)*a+weight*b for a,b in zip(normal,diverted)),"A"
    if case == "one_half":
        return (compact(index,t,(23,31)),"A") if index<8 else ((85,9),None)
    if case == "three_regions":
        return (compact(index,t,[(20,18),(51,53),(80,19)][index//5]),str(index//5)) if index<15 else ((6,61),None)
    if case == "actual_split_merge":
        proportion = ramp(t,12,19)-ramp(t,38,46)
        x = 24+52*proportion if side else 24
        truth = "B" if side and 19<=t<46 else "A"
        return compact(index,t,(x,32)),truth
    near = 0.
    if case == "brief_proximity":
        near = 18*(ramp(t,17,19)-ramp(t,20,22))
    center = (24+near,30) if side==0 else (76-near,35)
    return compact(index,t,center),"A" if side==0 else "B"


def fixture(case):
    if case not in CASES:
        raise ValueError(case)
    fps = 10.
    frames = int(CASES[case]*fps)+1
    people_count = {"one_half":9,"three_regions":16}.get(case,12)
    views,truth,layout = [],[],[]
    for frame in range(frames):
        t=frame/fps
        observed, labels = [],{}
        for i in range(people_count):
            xy, label = place(case,i,t)
            gid = i+1
            segment, uncertainty = 0,.25
            if case == "misses_and_id_churn":
                if i in (1,7) and 15.5 <= t < 17.3:
                    continue
                if i in (2,8) and t >= 22:
                    gid += 100
                    segment = 1
                if i==5 and frame==184:
                    xy, uncertainty=(48.,55.),5.
            observed.append(Observation(gid,segment,"wide",f"wide_{gid}",xy,xy,uncertainty))
            labels[(gid,segment)]=(i+1,label)
        views.append(observed)
        truth.append(labels)
        if case=="actual_split_merge":
            layout.append("split_halves" if 19<=t<46 else "one_half")
        else:
            layout.append({"whole_pitch":"whole_pitch","transient_split":"whole_pitch","one_half":"one_half",
                           "three_regions":"multiple_regions"}.get(case,"split_halves"))
    data=dict(start=0.,end=CASES[case],fps=fps,frame_count=frames,ambiguity={},
              mapping={"sync":{"verified_by_event":True}})
    zone={"contour":np.array([[0,0],[100,0],[100,68],[0,68]])}
    return data,views,zone,truth,layout


def score(series,truth,layouts,warmup_s=10):
    tp=fp=fn=count_ok=layout_ok=unknown=compared=changes=0
    current = Counter()
    previous={}
    for item,labels,layout in zip(series,truth,layouts):
        if item["time_s"] < warmup_s:
            continue
        expected={physical:tag for physical,tag in labels.values()}
        states = item.get("group_states")
        prediction = {labels[key_for(o)][0]:cluster for cluster,people in item["groups"].items()
                      if (states[cluster] if states is not None else item["status"])=="confirmed"
                      for o in people}
        expected_pairs={pair for pair in combinations(sorted(expected),2)
                        if expected[pair[0]] is not None and expected[pair[0]]==expected[pair[1]]}
        predicted_pairs={pair for pair in combinations(sorted(prediction),2) if prediction[pair[0]]==prediction[pair[1]]}
        tp += len(expected_pairs & predicted_pairs)
        fp += len(predicted_pairs - expected_pairs)
        fn += len(expected_pairs - predicted_pairs)
        count_ok += len(set(prediction.values()))==len(set(expected.values())-{None})
        layout_ok += item["decision"]==layout
        unknown += item["decision"]=="indeterminate"
        current[item["decision"]]+=1
        for id in prediction.keys() & previous.keys():
            old_name,old_truth=previous[id]
            if old_truth is not None and old_truth==expected[id]:
                changes += old_name!=prediction[id]
                compared+=1
        previous={id:(group,expected[id]) for id,group in prediction.items()}
    count=sum(current.values())
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    return dict(evaluated_frames=count,group_count_accuracy=count_ok/count,layout_accuracy=layout_ok/count,
                pair_tp=tp,pair_fp=fp,pair_fn=fn,precision=precision,recall=recall,
                pair_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                frame_abstention=unknown/count,same_truth_adjacent_id_comparisons=compared,
                adjacent_id_switches_same_truth=changes,id_switch_fraction=changes/compared if compared else None)


def run_case(case,cfg,warmup_s=10):
    data,views,zone,truth,layouts=fixture(case)
    observed=list(decisions(data,views,zone,cfg))
    base=[dict(time_s=k/data["fps"],groups={"baseline-01":people},status="confirmed",decision="baseline_single_group")
          for k,people in enumerate(views)]
    baseline = score(base,truth,layouts,warmup_s)
    baseline["layout_accuracy"] = None  # The baseline emits no four-way layout prediction.
    return observed,score(observed,truth,layouts,warmup_s),baseline
