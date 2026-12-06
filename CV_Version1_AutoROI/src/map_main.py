import argparse,csv
from world_homography import OUT,load_json,save_json
from coordinate_transform import read_camera
from field_map import make_map
from field_geometry import dimensions, field_regions, limit_filtered_positions
from merge_tracks import merge
from trajectory_filter import smooth
from map_visualizer import render
from png_io import save_png

def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--zoom-offset',type=float,required=True,help='Add this to zoom timestamps to align with wide'); p.add_argument('--fps',type=float,default=20); p.add_argument('--ppm',type=float,default=10); p.add_argument('--gate',type=float,default=1.2); p.add_argument('--max-gap',type=float,default=.5); p.add_argument('--measurement-std',type=float,default=.35); p.add_argument('--accel-std',type=float,default=3.); p.add_argument('--preview',action='store_true'); a=p.parse_args()
    if min(a.fps,a.ppm,a.gate,a.max_gap,a.measurement_std,a.accel_std)<=0: p.error('Positive parameters required')
    cal=load_json(OUT/'world_calibration.json')
    field = dimensions()
    if [field['length_m'], field['width_m']] == cal['soccer_dimensions_m'] and 'track_outer' not in cal.get('regions', {}):
        cal['regions'] = {**cal.get('regions', {}), **field_regions(field)}
    w,wt,wm=read_camera('wide',cal,0); z,zt,zm=read_camera('zoom',cal,a.zoom_offset)
    start=max(wt[0],zt[0]); end=min(wt[1],zt[1]); fps=min(a.fps,wm['fps'],zm['fps'])
    if end<start: raise ValueError('No shared time interval. Check offset.')
    for cam,rows in [('wide',w),('zoom',z)]: write_csv(OUT/f'{cam}_world_tracks.csv',rows,['camera','key','t','x','y','confidence','kept'])
    bg,c=make_map(cal,a.ppm); save_png(OUT/'field_map.png',bg); save_json(OUT/'field_map_config.json',c)
    rows,mapping,links,n=merge(w+z,start,end,fps,cal['zoom_owned'],a.gate)
    if not rows: print('WARNING: no accepted tracks in common interval')
    fields=['frame','timestamp','global_id','x_raw','y_raw','camera','local_key','confidence','observed']; write_csv(OUT/'merged_world_tracks.csv',rows,fields)
    save_json(OUT/'global_id_mapping.json',{'mapping':mapping,'links':links,'zoom_offset_s':a.zoom_offset,'fps':fps,'start_s':start,'end_s':end,'sync_verified_by_code':False})
    final=limit_filtered_positions(smooth(rows,fps,a.max_gap,a.measurement_std,a.accel_std),cal)
    write_csv(OUT/'final_tracks.csv',final,fields+['segment','x_m','y_m','vx_mps','vy_mps','speed_mps','direction_deg','status'])
    render(bg,c,final,n,fps,OUT,start,a.preview); print('Saved final map in',OUT)
if __name__=='__main__': main()
