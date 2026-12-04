import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from roi_filter import draw_regions


def select(video, output, regions):
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f'Cannot read {video}')
    h, w = frame.shape[:2]
    scale = min(1., 1400/w, 800/h)
    sw, sh = round(w*scale), round(h*scale)
    sx, sy = sw/w, sh/h
    roi = {'image_width': w, 'image_height': h, 'regions': []}
    window = 'ROI editor'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        for name, mode in regions:
            points = []
            def mouse(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    points.append([min(w-1, round(x/sx)), min(h-1, round(y/sy))])
                elif event == cv2.EVENT_RBUTTONDOWN and points:
                    points.pop()
            cv2.setMouseCallback(window, mouse)
            print(f'{name} ({mode}): click vertices, Enter confirm, U undo, R reset, Esc cancel')
            while True:
                preview = draw_regions(frame.copy(), roi)
                if points:
                    pts = np.asarray(points, np.int32)
                    cv2.polylines(preview, [pts], False, (0,255,255), 3)
                    for p in points:
                        cv2.circle(preview, tuple(p), 5, (0,255,255), -1)
                preview = cv2.resize(preview, (sw,sh))
                cv2.putText(preview, f'{name} [{mode}] | Enter: save, U: undo, R: reset, Esc: cancel', (10,25), cv2.FONT_HERSHEY_SIMPLEX, .55,(0,255,255),2)
                cv2.imshow(window, preview)
                key = cv2.waitKey(20) & 255
                if key == 27:
                    raise SystemExit('ROI selection cancelled; nothing saved.')
                if key in (10,13) and len(points)>=3 and cv2.contourArea(np.asarray(points,np.float32))>0:
                    roi['regions'].append({'name':name,'mode':mode,'polygon':points.copy()})
                    break
                if key == ord('u') and points: points.pop()
                if key == ord('r'): points.clear()
    finally:
        cv2.destroyAllWindows()
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(roi,indent=2),encoding='utf-8')
    print(f'Saved {output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--video',default='input/wide.mp4')
    p.add_argument('--output',default='config/wide_roi.json')
    p.add_argument('--regions',nargs='+',default=['track:include','basketball:include','near_field:include','soccer_far:exclude'])
    a = p.parse_args()
    regions = [tuple(s.rsplit(':',1)) for s in a.regions]
    if any(m not in ('include','exclude','overlap') for n,m in regions): p.error('Invalid mode')
    select(a.video,a.output,regions)
