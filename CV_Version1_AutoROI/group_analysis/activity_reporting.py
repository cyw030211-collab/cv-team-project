"""Side-by-side activity maps and diagnostic output."""
from contextlib import ExitStack
import json

import cv2
import numpy as np
from visualize import COLORS, INK, MUTED, fit, label, panel, present_counts, writer

LAYOUT = {
    "whole_pitch":"Whole-pitch shared use",
    "split_halves":"Independent left and right halves",
    "one_half":"One-half use",
    "multiple_regions":"Independent spatial regions",
    "indeterminate":"Indeterminate",
}


def group_color(name):
    sequence = int(name.rsplit("-",1)[1])
    hsv = np.array([[[(17+sequence*69)%180,160,245]]],dtype=np.uint8)
    return tuple(map(int,cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)[0,0]))


def card(display, view, item, method, grid, width, height, baseline=False, heading=None):
    canvas = panel(width,height)
    label(canvas,heading or ("BASELINE" if baseline else "TRAJECTORY ACTIVITY"),(20,33),.8,thickness=2)
    title = "One group for every inside-pitch ID" if baseline else LAYOUT[item["decision"]]
    label(canvas,title,(20,65),.62,INK if item["decision"]!="indeterminate" else COLORS[0],2)
    label(canvas,f'{item["time_s"]:05.2f} s  |  {method.upper()}',(20,96),.56,MUTED)
    states = item.get("group_states")
    palette = {name:group_color(name) if state=="confirmed" else (233,167,111)
               for name,state in (states or {}).items()}
    palette.update({name:(76,180,251) for name in item.get("candidates",{})})
    colors = {row["cluster_id"]:palette.get(row["cluster_id"],group_color(row["cluster_id"]))
              for row,*_ in view["groups"] if row["zone"]=="soccer"}
    field = display.view(view,method,grid,colors)
    for person in item["uncertain"]:
        cv2.circle(field,display.pixel(person.xy),7,(125,170,255),1,cv2.LINE_AA)
    map_height = height-256
    canvas[112:112+map_height,:] = fit(field,width,map_height)
    lines = [(f'{row["cluster_id"]}  |  {present_counts(row)} observed IDs',colors[row["cluster_id"]])
             for row,*_ in view["groups"] if row["zone"]=="soccer"]
    caption = "Provisional groups" if item["status"]=="provisional" else "Observed group members"
    if states is not None:
        caption = "Confirmed / temporary hold / candidate"
        suffix = {}
        for name,state in states.items():
            suffix[name] = "confirmed" if state=="confirmed" else "hold"
        suffix.update({name:"candidate" for name in item.get("candidates",{})})
        lines = [(f'{row["cluster_id"]}  {present_counts(row)}  [{suffix.get(row["cluster_id"],"")}]',
                  colors[row["cluster_id"]]) for row,*_ in view["groups"] if row["zone"]=="soccer"]
    label(canvas,caption,(20,height-118),.50,MUTED)
    for i,(text,color) in enumerate(lines[:6]):
        x = 20 + (i%2)*(width//2)
        y = height-95 + (i//2)*22
        label(canvas,text,(x,y),.46,color)
    if len(lines)>6:
        label(canvas,f"+ {len(lines)-6} groups",(width//2,height-118),.46,MUTED)
    if not baseline:
        label(canvas,f'Individuals {len(item["individual"])}  |  uncertain {len(item["uncertain"])}',
              (20,height-26),.52,MUTED)
    else:
        label(canvas,"Input frame and map scale shared with activity mode",(20,height-26),.49,MUTED)
    return canvas


def render_activity(display,result,base,fps,grid,out,method,compare,start):
    width,height = 580,808
    with ExitStack() as stack:
        new_video = writer(stack,out/"activity_map.mp4",(width,height),fps)
        if compare:
            old_video = writer(stack,out/"baseline_map.mp4",(width,height),fps)
            paired = writer(stack,out/"baseline_vs_activity.mp4",(width*2,height),fps)
        for i,(view,item) in enumerate(zip(result["views"],result["activity_detail"])):
            current = card(display,view,item,method,grid,width,height)
            new_video.write(current)
            if compare:
                old = dict(time_s=start+i/fps,decision="baseline",uncertain=[],individual=[],status="confirmed")
                previous = card(display,base["views"][i],old,"hull",grid,width,height,baseline=True)
                old_video.write(previous)
                paired.write(cv2.hconcat([previous,current]))
            if (i+1)%200==0:
                print(f"Rendered {i+1}/{len(result['views'])} frames.",flush=True)


def windows_csv(windows):
    records = [dict(frame=w["frame"],time_s=w["time_s"],decision=w["decision"],reason=w["reason"],
                 proposed_layout=w["proposed_layout"],proposal_reason=w["proposal_reason"],
                 window_s=w["window_s"],recent_ids=w["recent_ids"],eligible_ids=w["eligible_ids"],
                 support_edges=w["support_edges"],sync_verified=w["sync_verified"],
                 active_ids=" ".join(w["active_ids"]),
                 candidate_sizes=" ".join(map(str,w["candidate_sizes"])),
                 group_evidence=json.dumps(w["groups"]),pair_evidence=json.dumps(w["relations"])) for w in windows]
    for record,w in zip(records,windows):
        if "maintenance" in w:
            record["maintenance_evidence"] = json.dumps(w["maintenance"])
    return records
