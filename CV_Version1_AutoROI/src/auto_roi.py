"""Fit zoom -> wide ground-plane homography and generate complementary ROI files."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from field_geometry import dimensions
from field_lines import camera_world_matrices, fit_lines, line_errors, line_names, select_lines
from png_io import save_png
from roi_filter import draw_regions

ROOT = Path(__file__).resolve().parents[1]


def reference(path, seconds=0.):
    cap = cv2.VideoCapture(str(path))
    try:
        if seconds:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps<=0:
                raise RuntimeError(f'Cannot determine frame rate for {path}')
            frame_id = round(seconds*fps)
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if (count>0 and frame_id>=count) or not cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id):
                raise RuntimeError(f'Cannot seek to {seconds:.3f}s in {path}; check the zoom offset')
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f'Cannot read {path} at {seconds:.3f}s')
        return frame
    finally:
        cap.release()


def select_polygon(frame, title):
    h, w = frame.shape[:2]
    footer_height = 46
    scale = min(1., 1400/w, (780-footer_height)/h)
    sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
    points = []
    window = 'Auto ROI selection'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    def mouse(event, x, y, flags, param):
        if not (0<=x<sw and 0<=y<sh):
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([min(w-1,x*w/sw), min(h-1,y*h/sh)])
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
    cv2.setMouseCallback(window, mouse)
    print(title, flush=True)
    try:
        while True:
            img = cv2.resize(frame, (sw,sh))
            pts = np.rint(np.asarray(points).reshape(-1,2)*[sw/w,sh/h]).astype(np.int32)
            if len(pts)>=2:
                cv2.polylines(img,[pts],len(pts)>=3,(0,255,255),2)
            for i,p in enumerate(pts):
                cv2.circle(img,tuple(p),5,(0,255,255),-1)
                cv2.putText(img,str(i+1),tuple(p+[7,-7]),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
            img = cv2.copyMakeBorder(img,0,footer_height,0,0,cv2.BORDER_CONSTANT,value=(0,0,0))
            cv2.putText(img,f'{title} | {len(points)} vertices (min 3)',(8,sh+17),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
            cv2.putText(img,'Click: add | U: undo | R: reset | Enter: confirm | Esc: cancel',(8,sh+36),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
            cv2.imshow(window,img)
            k=cv2.waitKey(20)&255
            if k==27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                raise SystemExit('Cancelled: no new ROI saved.')
            if k==ord('u') and points: points.pop()
            if k==ord('r'): points.clear()
            if k in (10,13) and len(points)>=3:
                return np.asarray(points,np.float64)
    finally:
        cv2.destroyAllWindows()


def project(points,H):
    pts=np.asarray(points,np.float64).reshape(-1,2)
    homogeneous=np.column_stack([pts,np.ones(len(pts))])@H.T
    z=homogeneous[:,2]
    if np.any(~np.isfinite(homogeneous)) or np.any(np.abs(z)<1e-10) or (np.any(z>0) and np.any(z<0)):
        raise ValueError('Invalid projection: points cross the projective horizon.')
    return homogeneous[:,:2]/z[:,None]


def validate_polygon(poly):
    p=np.asarray(poly,np.float64)
    if len(p)<3 or not np.isfinite(p).all() or len(np.unique(p,axis=0))!=len(p) or abs(cv2.contourArea(p.astype(np.float32)))<1:
        raise ValueError('Invalid polygon.')
    # Simple polygon: reject crossing or touching non-adjacent edges.
    def cross(a,b,c):
        u=b-a; v=c-a
        return u[0]*v[1]-u[1]*v[0]
    def intersects(a,b,c,d):
        if np.any(np.maximum(np.minimum(a,b),np.minimum(c,d))>np.minimum(np.maximum(a,b),np.maximum(c,d))): return False
        return cross(a,b,c)*cross(a,b,d)<=0 and cross(c,d,a)*cross(c,d,b)<=0
    n=len(p)
    for i in range(n):
        for j in range(i+1,n):
            if j==i+1 or (i==0 and j==n-1): continue
            if intersects(p[i],p[(i+1)%n],p[j],p[(j+1)%n]):
                raise ValueError('Self-intersecting polygon; click around its perimeter.')
    return p


def make_rois(poly,H,wide_shape,zoom_shape):
    poly=validate_polygon(poly)
    projected=validate_polygon(project(poly,H))
    wh,ww=wide_shape[:2]; zh,zw=zoom_shape[:2]
    # Keep the exact projected polygon, rather than clipping vertices independently.
    # pointPolygonTest only sees points inside the decoded image anyway.
    if np.any(np.abs(projected)>max(ww,wh)*20):
        raise ValueError('Projected ROI extremely far outside image; check correspondences.')
    if projected[:,0].max()<0 or projected[:,0].min()>ww-1 or projected[:,1].max()<0 or projected[:,1].min()>wh-1:
        raise ValueError('Projected ROI outside wide image.')
    wide={'image_width':ww,'image_height':wh,'regions':[{'name':'zoom_owned','mode':'exclude','polygon':projected.tolist()}]}
    zoom={'image_width':zw,'image_height':zh,'regions':[{'name':'soccer','mode':'include','polygon':poly.tolist()}]}
    return wide,zoom


def add_track_boundary(roi, cfg, image_to_world):
    track = cfg.get('running_track')
    if track:
        roi['track_outer_px'] = project(track['outer_m'], np.linalg.inv(image_to_world)).tolist()
        for region in roi['regions']:
            if region['name'] == 'soccer' and region['mode'] == 'include':
                region['name'] = 'zoom_owned'
    return roi


def confirm(wide,zoom,wr,zr):
    window='Verify auto ROI'
    images=[]
    for frame,roi,label in [(wide,wr,'WIDE: red = excluded'),(zoom,zr,'ZOOM: green = included')]:
        img=draw_regions(frame.copy(),roi)
        h,w=img.shape[:2]; s=min(1.,680/w,650/h)
        img=cv2.resize(img,(max(1,round(w*s)),max(1,round(h*s))))
        cv2.putText(img,label,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
        images.append(img)
    h=max(i.shape[0] for i in images)
    canvas=np.zeros((h+32,sum(i.shape[1] for i in images),3),np.uint8)
    x=0
    for img in images:
        canvas[:img.shape[0],x:x+img.shape[1]]=img; x+=img.shape[1]
    cv2.putText(canvas,'Enter: save | Esc: cancel (check ground coverage!)',(8,h+23),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
    try:
        cv2.imshow(window,canvas)
        while True:
            key=cv2.waitKey(30)&255
            if key in (10,13): return
            if key==27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1: raise SystemExit('Cancelled: no new ROI saved.')
    finally: cv2.destroyAllWindows()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zoom-offset',type=float,help='Seconds added to the Zoom timestamp to align it with Wide')
    p.add_argument('--wide-start',type=float,help='Wide reference time in seconds')
    p.add_argument('--zoom-start',type=float,help='Zoom reference time in seconds')
    p.add_argument('--improved',action='store_true',help='Preserve original ROI and save under output/improved/registration')
    a=p.parse_args()
    if a.wide_start is not None or a.zoom_start is not None:
        if a.wide_start is None or a.zoom_start is None or a.zoom_offset is not None:
            p.error('Use --wide-start and --zoom-start together, without --zoom-offset')
        if not np.isfinite([a.wide_start,a.zoom_start]).all() or min(a.wide_start,a.zoom_start)<0:
            p.error('Reference times must be finite and nonnegative')
        reference_times = {'wide': a.wide_start, 'zoom': a.zoom_start}
        offset = a.wide_start-a.zoom_start
    else:
        offset = a.zoom_offset if a.zoom_offset is not None else 0.
        if not np.isfinite(offset): p.error('Zoom offset must be finite')
        reference_times = {'wide': max(0.,offset), 'zoom': max(0.,-offset)}
    cfg=json.loads((ROOT/'config/settings.json').read_text(encoding='utf-8'))
    print(f"Reference times: wide {reference_times['wide']:.3f}s, zoom {reference_times['zoom']:.3f}s",flush=True)
    print(f'Zoom offset for the map: {offset:+.6g}s',flush=True)
    wide,zoom = (reference(ROOT/cfg['cameras'][cam]['video'],seconds)
                 for cam,seconds in reference_times.items())
    wide_lines = select_lines(wide,'wide',line_names())
    zoom_lines = None
    while True:
        zoom_lines = select_lines(zoom,'zoom',list(wide_lines),existing=zoom_lines)
        targets = {name:wide_lines[name]['pixels'] for name in zoom_lines}
        try:
            H = fit_lines(zoom_lines,targets,zoom.shape[:2][::-1],wide.shape[:2][::-1],image_pair=True)
            errors = line_errors(H,zoom_lines,targets)
            break
        except (ValueError,np.linalg.LinAlgError) as error:
            print(f'Zoom-to-Wide fitting failed: {error} Review Zoom lines or press Esc to restart.',flush=True)
    for error in sorted(errors,key=lambda row:row['error_m'],reverse=True):
        print(f"{error['line']}: {error['error_m']:.1f} Wide pixels, {error['error_px']:.1f} Zoom pixels")
    poly = select_polygon(zoom,'ZOOM: trace usable ground ROI perimeter')
    sources = {}
    for cam in ('wide','zoom'):
        path = (ROOT/cfg['cameras'][cam]['video']).resolve()
        info = path.stat()
        sources[cam] = dict(path=str(path),size=info.st_size,mtime_ns=info.st_mtime_ns)
    wr,zr=make_rois(poly,H,wide.shape,zoom.shape)
    field = dimensions()
    matrices = camera_world_matrices(field, wide_lines, wide.shape[:2][::-1], H)
    for camera, roi in [('wide',wr), ('zoom',zr)]:
        add_track_boundary(roi, field, matrices[camera])
    depth = H[2]@np.r_[poly[0],1.]
    if np.linalg.slogdet(H)[0]*depth<0:
        raise ValueError('Field orientation reverses between cameras. Check that near/far and left/right name the same physical sides.')
    confirm(wide,zoom,wr,zr)
    out=ROOT/'output'/('improved/registration' if a.improved else 'registration'); out.mkdir(parents=True,exist_ok=True)
    for cam,frame,roi in [('wide',wide,wr),('zoom',zoom,zr)]:
        path=(out if a.improved else ROOT/'config')/f'{cam}_roi.json'
        path.write_text(json.dumps(roi,indent=2),encoding='utf-8')
        for suffix,img in [('reference',frame),('roi_preview',draw_regions(frame.copy(),roi))]:
            save_png(out / f'{cam}_{suffix}.png', img)
    report = dict(
        method='direct_field_lines', H_zoom_to_wide=H.tolist(),
        line_observations={'wide':wide_lines,'zoom':zoom_lines},
        line_errors=[dict(line=row['line'],wide_px=row['error_m'],zoom_px=row['error_px']) for row in errors],
        zoom_offset_s=offset, reference_times_s=reference_times, sources=sources,
        wide_source=cfg['cameras']['wide']['video'], zoom_source=cfg['cameras']['zoom']['video'],
        coordinate_system='original decoded pixels, ground plane only')
    (out/'registration.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Saved registration in {out} and ROI definitions in {out if a.improved else ROOT/"config"}')

if __name__=='__main__': main()
