import argparse
import json
import math
from pathlib import Path
from contextlib import ExitStack
import cv2
from auto_roi import add_track_boundary
from field_geometry import dimensions
from field_lines import camera_world_matrices
from data_logger import csv_writer, save_json, STATS
from detector import create_model, make_outside_roi_enhancer, track_frame
from occlusion import OcclusionOverlay
from png_io import save_png
from tracker import extract_tracks
from roi_filter import classify, draw_regions
from visualizer import Visualizer

ROOT = Path(__file__).resolve().parents[1]


def load_camera_roi(camera, cameras, output_root):
    cfg = cameras[camera]
    if not cfg.get('roi'):
        return None
    video = ROOT/cfg['video']
    roi_path = ROOT/cfg['roi']
    wide_path = ROOT/cameras['wide']['roi'] if cameras.get('wide', {}).get('roi') else None
    reg_dir = ROOT/'output/registration'
    improved_roi = output_root/'registration'/f'{camera}_roi.json'
    if output_root == ROOT/'output/improved' and improved_roi.is_file():
        if improved_roi.stat().st_mtime_ns < video.stat().st_mtime_ns:
            raise ValueError('ROI is older than the input video. Run python src/auto_roi.py --improved first.')
        reg_dir, roi_path, wide_path = improved_roi.parent, improved_roi, improved_roi.parent/'wide_roi.json'
    if not roi_path.is_file():
        raise FileNotFoundError(f'{roi_path} missing. Run python src/auto_roi.py first.')
    roi = json.loads(roi_path.read_text(encoding='utf-8'))
    field = dimensions()
    reg_path = reg_dir/'registration.json'
    if not field.get('running_track'):
        roi.pop('track_outer_px', None)
        return roi
    if not reg_path.is_file() or wide_path is None:
        return roi
    # Reproject the site outline using the lines stored by earlier AutoROI versions.
    reg = json.loads(reg_path.read_text(encoding='utf-8'))
    if reg.get('method') != 'direct_field_lines':
        return roi
    info = video.stat()
    identity = dict(path=str(video.resolve()), size=info.st_size, mtime_ns=info.st_mtime_ns)
    if reg['sources'][camera] != identity:
        raise ValueError(f'{camera}: video changed. Rerun AutoROI for these inputs.')
    wide = json.loads(wide_path.read_text(encoding='utf-8'))
    matrices = camera_world_matrices(field, reg['line_observations']['wide'],
        (wide['image_width'], wide['image_height']), reg['H_zoom_to_wide'])
    return add_track_boundary(roi, field, matrices[camera])


def process(camera, settings, limit=None, preview=False, output_root=ROOT/'output', start_seconds=0.,
            overrides=None):
    cfg = settings['cameras'][camera]
    # Per-camera detector settings (e.g. a larger input for the distant Wide view);
    # explicit command-line values still win.
    settings = {**settings, **cfg.get('detector', {}), **(overrides or {})}
    path = ROOT / cfg['video']
    out = output_root / camera
    out.mkdir(parents=True, exist_ok=True)
    roi = load_camera_roi(camera, settings['cameras'], output_root)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot open {path}')
    writer = None
    frame_id = 0
    processed = 0
    last_ts = -1.
    fallback_count = 0
    status = 'incomplete'
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps<=0: raise RuntimeError('Invalid FPS')
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_id = round(start_seconds * fps)
        if frame_id and ((total>0 and frame_id>=total) or not cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id)):
            raise ValueError(f'{camera}: cannot start at {start_seconds:g}s')
        ok, frame = cap.read()
        if not ok: raise RuntimeError('Empty video')
        h,w = frame.shape[:2]
        occlusion = None
        if cfg.get('background') and cfg.get('fence_polygon_normalized'):
            background = ROOT / cfg['background']
            if background.is_file():
                occlusion = OcclusionOverlay(background, frame.shape, cfg['fence_polygon_normalized'])
            else:
                print(f'{camera}: background unavailable ({background}); occlusion overlay disabled', flush=True)
        if roi and (roi['image_width'],roi['image_height']) != (w,h):
            raise ValueError('ROI resolution differs from video resolution')
        contrast = cfg.get('outside_roi_contrast',{})
        outside_enhancer = None
        if contrast.get('enabled'):
            # A request scoped to the exterior must never brighten the whole image.
            settings = dict(settings,clahe=False)
            outside_enhancer = make_outside_roi_enhancer(roi,frame.shape,contrast)
            if outside_enhancer is None:
                print(f'{camera}: no zoom_owned exclusion in ROI; exterior contrast skipped',flush=True)
        # Detect on a subsample matching the map frame rate; skipped frames are only grabbed.
        detect_fps = settings.get('detect_fps')
        stride = max(1, round(fps/detect_fps)) if detect_fps else 1
        scale = float(settings.get('detected_video_scale', 1.0))
        if not 0 < scale <= 1:
            raise ValueError('detected_video_scale must be in (0, 1]')
        video_size = (max(2, round(w*scale)//2*2), max(2, round(h*scale)//2*2))
        save_png(out / f'{camera}_reference.png', frame)
        if roi:
            save_png(out / f'{camera}_roi_preview.png', draw_regions(frame.copy(), roi))
            save_json(out/f'{camera}_roi_used.json',roi)
        writer = cv2.VideoWriter(str(out/f'{camera}_detected.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps/stride,video_size)
        if not writer.isOpened(): raise RuntimeError('Cannot create output MP4')
        offset = float(cfg.get('offset_seconds',0))
        meta = dict(camera_id=camera,source=str(path),fps=fps,width=w,height=h,source_frame_count=total,
                    coordinate_system='original decoded image pixels, origin top-left, no undistortion',
                    timestamp_method='CAP_PROP_POS_MSEC with monotonic FPS fallback',offset_seconds=offset,
                    sync_verified=False,model=settings['model'],imgsz=settings['imgsz'],conf=settings['conf'],
                    quantize=settings.get('quantize'),
                    iou=settings['iou'],tracker=settings['tracker'],
                    clahe=outside_enhancer is not None or settings.get('clahe',False),
                    clahe_scope=('outside_zoom_owned' if outside_enhancer else
                                 'full_frame' if settings.get('clahe') else 'off'),
                    outside_roi_contrast=contrast,
                    start_frame=frame_id,start_seconds_requested=start_seconds,
                    detect_stride=stride,detect_fps=fps/stride,detected_video_size=list(video_size))
        model = create_model(settings)
        vis = Visualizer()
        with ExitStack() as stack:
            def csv_open(name,fields=None):
                f = stack.enter_context((out/name).open('w',newline='',encoding='utf-8'))
                return csv_writer(f,fields) if fields else csv_writer(f)
            raw = csv_open(f'{camera}_raw_tracks.csv')
            kept = csv_open(f'{camera}_tracks.csv')
            stats = csv_open('detection_stats.csv',STATS)
            while ok and (limit is None or processed<limit):
                ts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000.
                if not math.isfinite(ts) or ts<0 or ts<=last_ts or (frame_id and ts==0):
                    ts = max(frame_id/fps,last_ts+1/fps)
                    fallback_count += 1
                last_ts = ts
                result = track_frame(model,frame,settings,outside_enhancer)
                rows = extract_tracks(result,frame_id,ts,camera,offset)
                selected = []
                for r in rows:
                    region, overlap, keep = classify((r['foot_x'],r['foot_y']),roi)
                    r.update(region_id=region,is_overlap=int(overlap),is_kept=int(keep))
                    raw.writerow(r)
                    if keep:
                        kept.writerow(r)
                        selected.append(r)
                stats.writerow(dict(frame_id=frame_id,timestamp=ts,sync_timestamp=ts+offset,
                    detections=len(result.boxes) if result.boxes is not None else 0,tracked=len(rows),kept=len(selected),
                    mean_confidence=sum(r['confidence'] for r in selected)/len(selected) if selected else ''))
                display = occlusion.draw_rows(frame, rows, selected, roi, ts) if occlusion else selected
                display_frame = result.orig_img if outside_enhancer is not None else frame
                img=vis.draw(display_frame,display,roi,camera,frame_id,ts)
                writer.write(img if video_size==(w,h) else cv2.resize(img,video_size,interpolation=cv2.INTER_AREA))
                frame_id+=1
                processed+=1
                if processed%100==0: print(f'{camera}: {frame_id}/{total or "?"}',flush=True)
                if preview:
                    s=min(1,1280/w,720/h)
                    cv2.imshow(camera,cv2.resize(img,(round(w*s),round(h*s))))
                    if cv2.waitKey(1)&255==27:
                        status='stopped_by_user'; break
                for _ in range(stride-1):
                    if not cap.grab():
                        ok=False
                        break
                    frame_id+=1
                if ok:
                    ok,frame=cap.read()
            else:
                status='limited' if limit is not None and processed>=limit else 'completed_decode'
    finally:
        cap.release()
        if writer is not None: writer.release()
        if preview: cv2.destroyAllWindows()
        if 'meta' in locals():
            meta.update(processed_frames=processed,timestamp_fallback_frames=fallback_count,status=status)
            save_json(out/f'{camera}_metadata.json',meta)
    print(f'{camera}: {status}, {processed} frames -> {out}')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--camera',choices=['wide','zoom','both'],default='both')
    p.add_argument('--limit',type=int)
    p.add_argument('--preview',action='store_true')
    p.add_argument('--wide-start',type=float,default=0.,help='Start processing Wide at this original video time in seconds')
    p.add_argument('--zoom-start',type=float,default=0.,help='Start processing Zoom at this original video time in seconds')
    p.add_argument('--improved',action='store_true',help='Write into output/improved')
    p.add_argument('--model')
    p.add_argument('--imgsz',type=int)
    p.add_argument('--conf',type=float)
    p.add_argument('--iou',type=float)
    p.add_argument('--tracker',help='ByteTrack or BoT-SORT YAML path, relative to project')
    p.add_argument('--clahe',action='store_true',help='Apply luminance CLAHE before inference')
    p.add_argument('--detect-fps',type=float,help='Detection rate; 0 processes every frame (default: settings.json)')
    a=p.parse_args()
    starts = {'wide':a.wide_start,'zoom':a.zoom_start}
    if any(not math.isfinite(value) or value<0 for value in starts.values()):
        p.error('Start times must be finite and nonnegative')
    settings=json.loads((ROOT/'config/settings.json').read_text(encoding='utf-8'))
    overrides = {}
    for key in ('model','imgsz','conf','iou','tracker'):
        value = getattr(a,key)
        if value is not None:
            settings[key] = overrides[key] = value
    if settings['imgsz']<=0 or not all(0<=settings[k]<=1 for k in ('conf','iou')):
        p.error('Invalid detector size, confidence or IoU')
    settings['clahe'] = a.clahe
    if a.detect_fps is not None:
        if not math.isfinite(a.detect_fps) or a.detect_fps<0:
            p.error('--detect-fps must be finite and nonnegative')
        settings['detect_fps'] = a.detect_fps or None
    settings['tracker']=str(ROOT/settings['tracker'])
    overrides.pop('tracker', None)
    output_root = ROOT/'output/improved' if a.improved else ROOT/'output'
    for cam in (['wide','zoom'] if a.camera=='both' else [a.camera]):
        process(cam,settings,a.limit,a.preview,output_root,starts[cam],overrides)

if __name__=='__main__': main()
