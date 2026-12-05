import cv2
import numpy as np
from collections import deque
from roi_filter import draw_regions


class Visualizer:
    def __init__(self):
        self.history = {}

    def draw(self, frame, rows, roi, camera, frame_id, timestamp):
        img = draw_regions(frame.copy(), roi)
        active = set()
        for r in rows:
            tid = r['track_id']
            active.add(tid)
            p = (round(r['foot_x']),round(r['foot_y']))
            hist = self.history.setdefault(tid,deque(maxlen=30))
            hist.append(p)
            x1,y1,x2,y2 = (round(r[k]) for k in ('x1','y1','x2','y2'))
            if r.get('occlusion_estimate'):
                c = (255, 180, 70)
                label = f"{r['local_key']} estimated"
            else:
                c = (70,220,70) if not r['is_overlap'] else (0,200,255)
                label = f"{r['local_key']} {r['confidence']:.2f}"
            cv2.rectangle(img,(x1,y1),(x2,y2),c,2)
            cv2.circle(img,p,4,(0,255,255),-1)
            cv2.putText(img,label,(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,c,2)
            if len(hist)>1:
                cv2.polylines(img,[np.array(hist,np.int32)],False,c,2)
        for tid in list(self.history):
            if tid not in active: del self.history[tid]
        cv2.putText(img,f'{camera} | frame {frame_id} | {timestamp:.3f}s | people {len(rows)}',(10,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
        return img
