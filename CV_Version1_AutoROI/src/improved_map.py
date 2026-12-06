"""Run improved field mapping from existing tracking CSVs, leaving baseline outputs intact."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import cv2
import numpy as np

from calibration import BASE, CAMERAS, calibrate, stats
from field_geometry import ROOT, IMPROVED, limit_filtered_positions
from field_map import make_map
from improved_tracks import (
    bins, combine, export_row, read_csv, retain_overlapping_tracks, synchronization, transform, write_csv,
)
from map_diagnostics import comparison, images
from map_visualizer import render
from png_io import save_png
from trajectory_filter import smooth
from world_homography import load_json, save_json

TRACK_FIELDS = ['timestamp','sync_timestamp','frame_id','global_id','local_id','camera_id','team',
                'x_raw_m','y_raw_m','x_filtered_m','y_filtered_m','vx_mps','vy_mps','speed_mps',
                'direction_deg','confidence','position_uncertainty','tracking_status',
                'is_interpolated','is_outlier','match_confidence','occluded_by','recovered_from']


def raw_positions(rows):
    last = {}
    result = []
    for r in rows:
        gid = r['global_id']
        x,y = r['x_raw'],r['y_raw']
        v = np.zeros(2)
        if gid in last:
            previous = last[gid]
            dt = r['timestamp']-previous['timestamp']
            if 0<dt<=.5:
                v = (np.array([x,y])-[previous['x_raw'],previous['y_raw']])/dt
        last[gid]=r
        speed = float(np.linalg.norm(v))
        result.append(dict(r,segment=0,x_m=x,y_m=y,vx_mps=v[0],vy_mps=v[1],speed_mps=speed,
                           direction_deg=float(np.degrees(np.arctan2(v[1],v[0]))) if speed>.15 else '',
                           status='measured'))
    return result


def metrics(rows):
    counts = Counter(r['status'] for r in rows)
    distances, speeds, jumps = [],[],[]
    groups = defaultdict(list)
    for r in rows:
        if r['x_raw']!='':
            distances.append(np.hypot(float(r['x_raw'])-float(r['x_m']),float(r['y_raw'])-float(r['y_m'])))
        if r['speed_mps']!='':
            speeds.append(float(r['speed_mps']))
        groups[r['global_id']].append(r)
    for group in groups.values():
        group.sort(key=lambda r:int(r['frame']))
        for a,b in zip(group,group[1:]):
            if int(b['frame'])-int(a['frame'])==1 and a['x_raw']!='' and b['x_raw']!='':
                jumps.append(np.hypot(float(b['x_raw'])-float(a['x_raw']),float(b['y_raw'])-float(a['y_raw'])))
    def percentiles(values):
        return dict(zip(('median','p90','p95','p99','max'),np.percentile(values,[50,90,95,99,100]).tolist())) if values else {}
    return dict(status=dict(counts), observed_global_ids=len(groups), correction_m=percentiles(distances),
                raw_consecutive_jumps_m=percentiles(jumps), speeds_over_9_mps=sum(x>9 for x in speeds),
                track_length_rows=percentiles([len(x) for x in groups.values()]))


def final_rows(rows):
    for r in rows:
        yield dict(r,sync_timestamp=r['timestamp'],frame_id=r['frame'],
                   local_id=r['local_key'].partition('_')[2],camera_id=r['camera'],
                   team=r.get('team','Unknown'),x_raw_m=r['x_raw'],y_raw_m=r['y_raw'],
                   x_filtered_m=r['x_m'],y_filtered_m=r['y_m'],tracking_status=r['status'],
                   is_interpolated=int(r['status']=='interpolated'),is_outlier=int(r['status']=='rejected'),
                   match_confidence=r.get('match_confidence',''),position_uncertainty=r.get('position_uncertainty',''))


def log_corrections(path, rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['global_id']].append(r)
    report = []
    for group in groups.values():
        for i,r in enumerate(group):
            if r['x_raw']=='':
                continue
            delta = float(np.hypot(float(r['x_raw'])-float(r['x_m']),float(r['y_raw'])-float(r['y_m'])))
            if r['status']=='rejected' or delta>=1:
                near = [(p['timestamp'],p['x_raw'],p['y_raw']) for p in group[max(0,i-2):i+3]]
                report.append(dict(r,correction_m=delta,
                                   reason='innovation_or_speed_gate' if r['status']=='rejected' else 'large_correction',
                                   neighbor_raw=near))
    write_csv(path,report,['global_id','timestamp','correction_m','reason'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('full','singles','wide','zoom'),default='full')
    p.add_argument('--zoom-offset',type=float)
    p.add_argument('--fps',type=float,default=20)
    p.add_argument('--ppm',type=float,default=10)
    p.add_argument('--orientation',choices=('portrait','landscape'),default='portrait')
    p.add_argument('--color',choices=('camera','person','team','speed'),default='camera')
    p.add_argument('--filter',choices=('rts','kalman','off'),default='rts')
    p.add_argument('--details',action='store_true')
    p.add_argument('--marker-size',type=int,default=7)
    p.add_argument('--text-scale',type=float,default=.6)
    p.add_argument('--preview',action='store_true')
    p.add_argument('--skip-video-diagnostics',action='store_true')
    p.add_argument('--track-source',choices=('baseline','improved'),default='baseline')
    p.add_argument('--output-dir', type=Path, default=IMPROVED, help='Destination for map and analysis results')
    p.add_argument('--appearance',action='store_true',help='Sample upper-body HSV features from the original videos')
    p.add_argument('--threshold-m',type=float,default=.3,help='World homography RANSAC threshold in metres')
    a=p.parse_args()
    cv2.setNumThreads(2)
    if not np.isfinite([a.fps,a.ppm,a.text_scale,a.threshold_m]).all() or min(a.fps,a.ppm,a.marker_size,a.text_scale,a.threshold_m)<=0:
        p.error('Render parameters must be finite and positive')
    settings=load_json(ROOT/'config/improved_settings.json')
    detector_settings=load_json(ROOT/'config/settings.json')
    if min(settings['field_tolerance_m'],settings['buffer_m'])<0 or min(settings['tracklet_gap_s'],settings['association_gate_m'],*settings['measurement_std_m'].values())<=0:
        p.error('Invalid ROI, matching or uncertainty settings')
    sync=synchronization(settings,a.zoom_offset) if a.mode=='full' else {'scale':1.,'offset_s':0.,'verified_by_event':False}
    if a.mode=='full' and not sync['verified_by_event']:
        print('WARNING: synchronization is unverified. Fused outputs are provisional.')
    folders={name:a.output_dir/name for name in ('registration','calibration','world_tracks','merged','diagnostics','map','evaluation')}
    for folder in folders.values():
        folder.mkdir(parents=True,exist_ok=True)
    baseline_registration = BASE/'registration/registration.json'
    if baseline_registration.is_file():
        shutil.copy2(baseline_registration,folders['registration']/'baseline_registration.json')
    cal,report=calibrate(threshold=a.threshold_m, out=folders['calibration'])
    out=folders['map']
    bg,c=make_map(cal,a.ppm,a.orientation)
    save_json(out/'world_calibration.json',cal)
    save_json(out/'field_map_config.json',c)
    save_json(folders['evaluation']/'time_sync.json',sync)
    save_png(out/'field_map.png',bg)
    cameras=CAMERAS if a.mode in ('full','singles') else (a.mode,)
    data={}
    quality={}
    options=dict(color_mode=a.color,details=a.details,marker_size=a.marker_size,text_scale=a.text_scale)
    for cam in cameras:
        source=BASE if a.track_source=='baseline' else IMPROVED
        video=ROOT/detector_settings['cameras'][cam]['video'] if a.appearance else None
        rows,rejected,times,meta,frame_stats=transform(cam,cal,sync,settings,source,video)
        data[cam]=(rows,times,meta)
        write_csv(folders['world_tracks']/f'{cam}_world_tracks.csv',rows,['camera','key','timestamp','sync_timestamp','x','y','kept'])
        write_csv(folders['world_tracks']/f'{cam}_rejected_tracks.csv',rejected,['camera','key','frame_id','timestamp','reason'])
        quality[cam]=dict(raw_local_ids=len({r['key'] for r in rows+rejected}),
                         field_local_ids=len({r['key'] for r in rows}), field_rows=len(rows),
                         team_observations=dict(Counter(r['team'] for r in rows)),
                         rejected=dict(Counter(r['reason'] for r in rejected)),
                         frames_without_detector_boxes=sum(int(r['detections'])==0 for r in frame_stats),
                         frames_without_track_ids=sum(int(r['tracked'])==0 for r in frame_stats),
                         fps=meta['fps'], timestamp_fallback_frames=meta.get('timestamp_fallback_frames'))
        first,last=min(times.values()),max(times.values())
        fps=min(a.fps,meta['fps'])
        ids={k:i+1 for i,k in enumerate(sorted({r['key'] for r in rows}))}
        independent=[dict(r,kept=1) for r in rows]
        frames,count=bins(independent,first,last,fps,{k:k for k in ids})
        single=[export_row(r,k,first+k/fps,ids[r['key']])
                for k,g in sorted(frames.items()) for r in g]
        render(bg,c,raw_positions(single),count,fps,out,first,a.preview and a.mode!='full',
               name=f'{cam}_only_map',save_trajectory=False,**options)
    if a.mode!='full':
        save_json(folders['evaluation']/'single_camera_metrics.json',quality)
        return
    start=max(min(x[1].values()) for x in data.values())
    end=min(max(x[1].values()) for x in data.values())
    if end<=start:
        p.error('No common time interval. Use --mode singles or verify synchronization.')
    fps=min(a.fps,*(x[2]['fps'] for x in data.values()))
    rows=[r for x in data.values() for r in x[0]]
    merged,n,mapping,links,stitched,ambiguities,duplicates=combine(rows,start,end,fps,settings)
    if not merged:
        print('WARNING: no accepted tracks in the shared interval')
    assert len({(r['frame'],r['global_id']) for r in merged})==len(merged)
    map_data=dict(mapping=mapping,links=links,zoom_offset_s=sync['offset_s'],sync=sync,
                  start_s=start,end_s=end,fps=fps)
    for name,records,fields in [
        ('merged_world_tracks',merged,['frame','global_id','x_raw','y_raw']),
        ('id_match_log',links,['wide','zoom','votes','accepted','match_confidence']),
        ('tracklet_merge_log',stitched,['before','after','cost','ambiguous']),
        ('ambiguous_matches',ambiguities,['frame','wide','zoom','reason']),
        ('duplicate_tracks',duplicates,['frame','global_id','selected','alternative','distance_m']),
    ]:
        write_csv(folders['merged']/f'{name}.csv',records,fields)
    raw=raw_positions(merged)
    occlusion_links = {(r['before'],r['after']) for r in stitched if not r['ambiguous']}
    final=raw if a.filter=='off' else smooth(
        merged,fps,rts=a.filter=='rts',max_speed=12,occlusion_links=occlusion_links,
        occlusion_gap=settings.get('tracklet_long_gap_s',2.0))
    final=retain_overlapping_tracks(final,merged,rows,mapping,start,fps,n)
    final = limit_filtered_positions(final, cal)
    recoveries = {}
    for r in final:
        if 'recovered_from' in r:
            source, target = r['recovered_from'], r['global_id']
            recoveries.setdefault((source,target),dict(source_global_id=source,global_id=target,first_frame=r['frame']))
    map_data['overlap_recoveries'] = list(recoveries.values())
    save_json(out/'global_id_mapping.json',map_data)
    save_json(folders['merged']/'global_id_mapping.json',map_data)
    write_csv(out/'final_tracks.csv',list(final_rows(final)),TRACK_FIELDS)
    log_corrections(folders['diagnostics']/'trajectory_corrections.csv',final)
    render(bg,c,raw,n,fps,out,start,name='merged_raw_map',save_trajectory=False,**options)
    render(bg,c,final,n,fps,out,start,a.preview,**options)
    images(bg,c,cal,folders['calibration'],folders['diagnostics'],final,settings['buffer_m'])
    if not a.skip_video_diagnostics:
        comparison(ROOT,out,folders['diagnostics'],final,rows,{cam:x[1] for cam,x in data.items()},
                   cal,start,fps,detector_settings)
    old_tracks,old_mapping = BASE/'map/final_tracks.csv',BASE/'map/global_id_mapping.json'
    baseline = None
    if old_tracks.is_file() and old_mapping.is_file():
        old,old_ids = read_csv(old_tracks),load_json(old_mapping)
        log_corrections(folders['diagnostics']/'baseline_trajectory_corrections.csv',old)
        baseline=dict(metrics(old),assigned_global_ids=len(set(old_ids['mapping'].values())),
                      cross_camera_links=len(old_ids['links']),zoom_offset_s=old_ids.get('zoom_offset_s'),
                      mapped_local_ids={c:sum(k.startswith(c+'_') for k in old_ids['mapping']) for c in CAMERAS})
    improved=dict(metrics(final),assigned_global_ids=len(set(mapping.values())),
                  cross_camera_links=sum(r['accepted'] for r in links),local_stitches=sum(not r['ambiguous'] for r in stitched))
    save_json(folders['evaluation']/'comparison_metrics.json',dict(
        baseline=baseline,improved=improved,cameras=quality,calibration=report['selected'],
        overlap_observations=sum(abs(r['roi_distance'])<=settings['buffer_m'] for r in rows),
        camera_selection_duplicates=len(duplicates),sync=sync,
        ground_truth_metrics='Unavailable: no surveyed point/person/detection ground truth'))
    print(f'Saved improved map and diagnostics to {a.output_dir}')


if __name__=='__main__':
    main()
