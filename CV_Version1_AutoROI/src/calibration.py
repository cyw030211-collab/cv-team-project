"""Build world calibration from the named soccer lines captured by AutoROI."""
import argparse
import csv

import numpy as np

from auto_roi import project, reference, validate_polygon
from field_geometry import IMPROVED, ROOT, dimensions
from field_lines import fit_lines, line_catalog, line_errors, overlay
from png_io import save_png
from world_homography import load_json, save_json

CAMERAS = ('wide','zoom')
BASE = ROOT/'output'


def stats(errors):
    e = np.asarray(errors)
    if not e.size:
        return None
    return dict(count=len(e),mean=float(e.mean()),rmse=float(np.sqrt(np.mean(e**2))),
                median=float(np.median(e)),max=float(e.max()),errors=e.tolist())


def calibrate(threshold=.3):
    out = IMPROVED/'calibration'
    improved_reg = IMPROVED/'registration/registration.json'
    reg_path = improved_reg if improved_reg.is_file() else BASE/'registration/registration.json'
    if not reg_path.is_file():
        raise SystemExit('Run python src/auto_roi.py --improved first to select the field lines.')
    reg = load_json(reg_path)
    if reg.get('method')!='direct_field_lines':
        raise SystemExit('Run python src/auto_roi.py --improved to create direct Zoom-to-Wide line registration.')
    settings = load_json(ROOT/'config/settings.json')
    videos = {c:(ROOT/settings['cameras'][c]['video']).resolve() for c in CAMERAS}
    for cam,path in videos.items():
        info = path.stat()
        identity = dict(path=str(path),size=info.st_size,mtime_ns=info.st_mtime_ns)
        if identity!=reg['sources'][cam]:
            raise SystemExit('Input videos changed. Run python src/auto_roi.py --improved again.')
    cfg = dimensions()
    catalog = line_catalog(cfg)
    L,W = cfg['length_m'],cfg['width_m']
    frames = {cam:reference(path,reg['reference_times_s'][cam]) for cam,path in videos.items()}
    observations = reg['line_observations']
    wide_to_world = fit_lines(observations['wide'],catalog,frames['wide'].shape[:2][::-1],(L,W))
    matrices = {'wide':wide_to_world,'zoom':wide_to_world@np.asarray(reg['H_zoom_to_wide'])}
    roi_path = reg_path.parent/'zoom_roi.json' if reg_path==improved_reg else ROOT/'config/zoom_roi.json'
    roi = load_json(roi_path)
    polygon = next(r['polygon'] for r in roi['regions'] if r['mode']=='include')
    improved_settings = load_json(ROOT/'config/improved_settings.json')
    manual = improved_settings.get('zoom_world_polygon')
    try:
        ownership = validate_polygon(manual if manual is not None else project(polygon,matrices['zoom']))
        roi_pixels = {cam:project(ownership,np.linalg.inv(H)).tolist() for cam,H in matrices.items()}
    except ValueError as ex:
        raise SystemExit(f'Zoom ROI cannot be projected: {ex}. Check the field line labels and ROI in AutoROI.') from ex
    out.mkdir(parents=True,exist_ok=True)
    metrics = {}
    for cam,H in matrices.items():
        rows = line_errors(H,observations[cam],catalog)
        metrics[cam] = dict(world_m=stats([r['error_m'] for r in rows]),
                            inverse_px=stats([r['error_px'] for r in rows]))
        save_png(out/f'{cam}_calibration_overlay.png',overlay(frames[cam],H,observations[cam],cfg))
        with (out/f'{cam}_line_errors.csv').open('w',newline='',encoding='utf-8') as file:
            writer = csv.DictWriter(file,fieldnames=['line','method','error_px','error_m'])
            writer.writeheader()
            writer.writerows(rows)
        if metrics[cam]['world_m']['rmse']>threshold:
            print(f'{cam}: fitted line RMS exceeds {threshold:g}m; review the overlay.')
    cal = dict(H_wide_to_world=matrices['wide'].tolist(),H_zoom_to_world=matrices['zoom'].tolist(),
               reference_sizes={c:list(frames[c].shape[:2][::-1]) for c in CAMERAS},
               field_dimensions=cfg,soccer_dimensions_m=[L,W],method='direct_field_lines',
               regions={'soccer':[[0,0],[L,0],[L,W],[0,W]]},zoom_owned=ownership.tolist())
    report = dict(selected='direct_field_lines',cameras=metrics,dimensions_verified=cfg['dimensions_verified'],
                  independent_validation=False,threshold_m=threshold,
                  reference_times_s=reg['reference_times_s'],
                  registration_source=str(reg_path.relative_to(ROOT)))
    save_json(out/'world_calibration.json',cal)
    save_json(out/'calibration_report.json',report)
    save_json(out/'roi_projection.json',dict(world=ownership.tolist(),pixel=roi_pixels))
    print('Saved line calibration and overlays in',out)
    return cal,report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threshold-m',type=float,default=.3,help='Line fit RMS warning threshold in metres')
    args=parser.parse_args()
    if not np.isfinite(args.threshold_m) or args.threshold_m<=0:
        parser.error('Threshold must be finite and positive')
    calibrate(args.threshold_m)


if __name__=='__main__':
    main()
