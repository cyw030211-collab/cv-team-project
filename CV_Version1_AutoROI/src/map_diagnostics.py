"""Render diagnostics without relying on frame numbers for camera synchronization."""
import json
from collections import defaultdict
from contextlib import ExitStack

import cv2
import numpy as np

from field_geometry import OUTPUT
from field_map import pixel
from png_io import save_png


def panel(frame, size=(480, 360)):
    w,h = size
    result = np.zeros((h,w,3), np.uint8)
    scale = min(w/frame.shape[1],h/frame.shape[0])
    sw,sh = max(1,round(frame.shape[1]*scale)),max(1,round(frame.shape[0]*scale))
    x,y = (w-sw)//2,(h-sh)//2
    result[y:y+sh,x:x+sw] = cv2.resize(frame,(sw,sh),interpolation=cv2.INTER_AREA)
    return result


def open_video(path,stack):
    cap = cv2.VideoCapture(str(path))
    stack.callback(cap.release)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {path}')
    return cap


def writer(path,fps,size,stack):
    out = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,size)
    stack.callback(out.release)
    if not out.isOpened():
        raise RuntimeError(f'Cannot create video: {path}')
    return out


class DetectedVideo:
    """Sequential reader of output/<camera>/<camera>_detected.mp4 addressed by original frame index."""

    def __init__(self, camera, stack, source=OUTPUT):
        meta = json.loads((source/camera/f'{camera}_metadata.json').read_text(encoding='utf-8'))
        self.camera = camera
        self.first = int(meta.get('start_frame', 0))
        self.stride = int(meta.get('detect_stride', 1))
        self.cap = open_video(source/camera/f'{camera}_detected.mp4', stack)
        self.index, self.frame = -1, None

    def at(self, original):
        target = max(0, (original-self.first)//self.stride)
        while self.index < target:
            ok, frame = self.cap.read()
            if not ok:
                break
            self.index, self.frame = self.index+1, frame
        if self.frame is None:
            raise RuntimeError(f'{self.camera}: detected video has no frames')
        return self.frame


def label(image, text):
    cv2.rectangle(image, (0, 0), (12+11*len(text), 30), (0, 0, 0), -1)
    cv2.putText(image, text, (8, 21), 0, .65, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def comparison_layout(views, map_frame, cell=(960, 540)):
    """Wide and zoom detections stacked on the left, the field map at full height on the right."""
    w, h = cell
    left = np.vstack([label(panel(v, cell), f'{c} detection') for c, v in views])
    mh = 2*h
    mw = round(map_frame.shape[1]*mh/map_frame.shape[0])//2*2
    right = label(cv2.resize(map_frame, (mw, mh), interpolation=cv2.INTER_AREA), 'field map')
    return np.hstack([left, right])


def comparison(root, out, diagnostics, final, rows, times, calibration, start, fps, settings, detections=OUTPUT):
    groups = defaultdict(list)
    raw = defaultdict(list)
    for r in final:
        groups[r['frame']].append(r)
    for r in rows:
        raw[r['camera'],r['frame_id']].append(r)
    cams = ('wide','zoom')
    indexes = {c:np.array(list(times[c])) for c in cams}
    clock = {c:np.array(list(times[c].values())) for c in cams}
    inverse = {c:np.linalg.inv(calibration[f'H_{c}_to_world']) for c in cams}
    with ExitStack() as stack:
        captures = {c:open_video(root/settings['cameras'][c]['video'],stack) for c in cams}
        detected = {c:DetectedVideo(c,stack,detections) for c in cams}
        mapvideo = open_video(out/'final_map.mp4',stack)
        combo = None
        repro = {c:writer(diagnostics/f'{c}_reprojection.mp4',fps,(960,540),stack) for c in cams}
        cache = {c:(-1,None) for c in cams}
        frame_idx = 0
        while True:
            ok, map_frame = mapvideo.read()
            if not ok:
                break
            stamp = start+frame_idx/fps
            views = []
            for cam in cams:
                i = int(np.searchsorted(clock[cam],stamp))
                options = [j for j in (i-1,i) if 0<=j<len(clock[cam])]
                pos = min(options,key=lambda j:abs(clock[cam][j]-stamp))
                desired = indexes[cam][pos]
                previous,original = cache[cam]
                while previous<desired:
                    ok,original=captures[cam].read()
                    if not ok:
                        raise RuntimeError(f'{cam}: video ended before timestamp table at frame {desired}')
                    previous+=1
                cache[cam]=(previous,original)
                views.append((cam,detected[cam].at(desired)))
                annotated=original.copy()
                for r in raw[cam,desired]:
                    cv2.circle(annotated,(round(r['foot_x']),round(r['foot_y'])),5,(0,215,255),-1)
                for r in groups[frame_idx]:
                    v=inverse[cam]@np.array([r['x_m'],r['y_m'],1])
                    if abs(v[2])>1e-10 and np.isfinite(v).all():
                        x,y=v[:2]/v[2]
                        if 0<=x<original.shape[1] and 0<=y<original.shape[0]:
                            cv2.circle(annotated,(round(x),round(y)),7,(255,200,0),2)
                display = panel(annotated,(960,540))
                cv2.putText(display,f'{cam} | raw foot: yellow | fused estimate: blue | {stamp:.2f}s',
                            (10,22),0,.52,(255,255,255),1)
                repro[cam].write(display)
            frame = comparison_layout(views,map_frame)
            if combo is None:
                combo = writer(out/'comparison.mp4',fps,(frame.shape[1],frame.shape[0]),stack)
            combo.write(frame)
            frame_idx+=1


def images(bg,c,calibration,cal_dir,diagnostics,final,buffer_m):
    roi = bg.copy()
    polygon = np.asarray(calibration['zoom_owned'],np.float32)
    # Draw the metric-width band around the projected polygon.
    points = np.asarray([pixel(p,c) for p in polygon],np.int32)
    overlay = roi.copy()
    cv2.fillPoly(overlay,[points],(160,110,40))
    cv2.polylines(overlay,[points],True,(85,180,250),max(1,round(2*buffer_m*c['ppm'])))
    roi = cv2.addWeighted(roi,.55,overlay,.45,0)
    cv2.polylines(roi,[points],True,(250,240,230),1)
    cv2.putText(roi,'Wide / Zoom / overlap band',(8,20),0,.45,(255,255,255),1)
    save_png(diagnostics/'roi_alignment.png',roi)
    overlays = []
    for cam in ('wide','zoom'):
        data = np.frombuffer((cal_dir/f'{cam}_calibration_overlay.png').read_bytes(),np.uint8)
        overlays.append(panel(cv2.imdecode(data,cv2.IMREAD_COLOR),(800,500)))
    save_png(diagnostics/'homography_error_map.png',np.hstack(overlays))
    before,after=bg.copy(),bg.copy()
    previous = {}
    for r in final:
        if r['x_raw']=='':
            continue
        k=(r['global_id'],r['segment'])
        a,b=pixel((r['x_raw'],r['y_raw']),c),pixel((r['x_m'],r['y_m']),c)
        if k in previous and previous[k][0]+1==r['frame']:
            cv2.line(before,previous[k][1],a,(0,170,255),1)
            cv2.line(after,previous[k][2],b,(255,150,45),1)
        previous[k]=(r['frame'],a,b)
    save_png(diagnostics/'trajectory_before_after.png',np.hstack([before,after]))
