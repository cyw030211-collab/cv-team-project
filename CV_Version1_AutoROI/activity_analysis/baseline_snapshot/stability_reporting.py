"""Render four policy views on the same timeline and inspect the handoff windows."""
from contextlib import ExitStack

import cv2
import numpy as np

from activity_reporting import card
from visualize import INK,MUTED,label,panel,save_png,writer

NAMES = {
    "activity":"ORIGINAL ACTIVITY",
    "partial":"PARTIAL CONFIRMATION",
    "hysteresis":"COVERAGE HYSTERESIS",
    "combined":"COMBINED",
}
CONFIRM=(163,219,113)
HOLD=(238,172,119)
CANDIDATE=(92,187,245)
SEPARATOR=(76,92,97)


def render_comparison(out,display,results,fps,grid,method):
    width,height=580,808
    with ExitStack() as stack:
        four=writer(stack,out/"four_policy_comparison.mp4",(width*2,height*2),fps)
        combined=writer(stack,out/"combined_activity_map.mp4",(width,height),fps)
        for i in range(len(results["activity"]["views"])):
            frames=[card(display,result["views"][i],result["activity_detail"][i],
                         method,grid,width,height,heading=NAMES[variant])
                    for variant,result in results.items()]
            joined=cv2.vconcat([cv2.hconcat(frames[:2]),cv2.hconcat(frames[2:])])
            four.write(joined)
            combined.write(frames[-1])
            if i in (279,299,309):
                save_png(out/f"comparison_frame_{i}.png",joined)
            if (i+1)%200==0:
                print(f"Rendered {i+1}/{len(results['activity']['views'])} comparison frames.",flush=True)


def selected_counts(item):
    state=item.get("group_states")
    confirmed=sum(x=="confirmed" for x in state.values()) if state is not None else (
        len(item["groups"]) if item["status"]=="confirmed" else 0
    )
    return confirmed,len(item["groups"])-confirmed,len(item.get("candidates",{}))


def pane(image,left,right,top,bottom,items,interval):
    start,end=interval
    selected=[x for x in items if start<=x["time_s"]<=end]
    scaled=lambda t:round(left+(right-left)*(t-start)/(end-start))
    maximum=max(4,max((max(selected_counts(x)) for x in selected),default=0))
    for n in (0,2,maximum):
        y=round(bottom-(bottom-top)*n/maximum)
        cv2.line(image,(left,y),(right,y),SEPARATOR,1)
        label(image,n,(left-18,y+5),.42,MUTED)
    for n,color in enumerate((CONFIRM,HOLD,CANDIDATE)):
        line=np.array([(scaled(x["time_s"]),round(bottom-(bottom-top)*selected_counts(x)[n]/maximum))
                       for x in selected],dtype=np.int32)
        cv2.polylines(image,[line],False,color,2,cv2.LINE_AA)
    for x,next_item in zip(selected,selected[1:]):
        if x["decision"]!="indeterminate":
            cv2.rectangle(image,(scaled(x["time_s"]),bottom+6),
                          (scaled(next_item["time_s"]),bottom+12),CONFIRM,-1)
    for t in np.linspace(start,end,5):
        col=scaled(t)
        label(image,f"{t:.1f}",(col-14,bottom+32),.42,MUTED)
    if start>0:
        for t in (13.95,14.95):
            col=scaled(t)
            for y in range(top,bottom,10):
                cv2.line(image,(col,y),(col,min(bottom,y+4)),INK,1)


def render_timeline(out,results):
    image=panel(1450,850)
    label(image,"ACTIVITY STABILITY  /  619 MEASURED FRAMES",(25,41),.84,thickness=2)
    for n,(text,color) in enumerate((("Confirmed groups",CONFIRM),("Temporarily retained",HOLD),("Unconfirmed candidates",CANDIDATE))):
        x=25+n*250
        cv2.line(image,(x,76),(x+24,76),color,2)
        label(image,text,(x+31,82),.48,MUTED)
    label(image,"Whole clip / time (s)",(283,119),.62,thickness=2)
    label(image,"Decision handoff / time (s)",(975,119),.62,thickness=2)
    for n,(variant,result) in enumerate(results.items()):
        y=144+n*163
        label(image,NAMES[variant],(25,y+40),.49,INK,1)
        data=result["activity_detail"]
        pane(image,283,809,y,y+111,data,(0,30.9))
        pane(image,930,1405,y,y+111,data,(12.5,21.8))
    label(image,"Green strip = whole-layout decision. Dotted markers = 13.95 s and 14.95 s.",
          (28,821),.54,MUTED)
    save_png(out/"activity_stability_timeline.png",image)
