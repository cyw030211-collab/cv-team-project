import csv,numpy as np
import cv2
from field_geometry import analysis_boundary
from world_homography import ROOT,project,load_json

def read_camera(cam,cal,offset):
    folder=ROOT/'output'/cam; meta=load_json(folder/f'{cam}_metadata.json')
    if [meta['width'],meta['height']]!=cal['reference_sizes'][cam]: raise ValueError('Reference resolution mismatch')
    H=np.asarray(cal[f'H_{cam}_to_world']); rows=[]
    boundary = analysis_boundary(cal)
    with (folder/f'{cam}_raw_tracks.csv').open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            try: xy=project([[float(r['foot_x']),float(r['foot_y'])]],H)[0]
            except ValueError: continue
            if not np.isfinite(xy).all(): continue
            if cv2.pointPolygonTest(boundary, tuple(xy), False) < 0:
                continue
            rows.append(dict(camera=cam,key=r['local_key'],t=float(r['timestamp'])+offset,x=float(xy[0]),y=float(xy[1]),confidence=float(r['confidence']),kept=int(r['is_kept'])))
    with (folder/'detection_stats.csv').open(newline='',encoding='utf-8') as f: times=[float(r['timestamp'])+offset for r in csv.DictReader(f)]
    if not times: raise ValueError(f'No processed frames for {cam}')
    return rows,(min(times),max(times)),meta
