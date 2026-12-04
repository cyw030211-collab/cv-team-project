import csv,numpy as np
from world_homography import ROOT,project,load_json

def read_camera(cam,cal,offset):
    folder=ROOT/'output'/cam; meta=load_json(folder/f'{cam}_metadata.json')
    if [meta['width'],meta['height']]!=cal['reference_sizes'][cam]: raise ValueError('Reference resolution mismatch')
    H=np.asarray(cal[f'H_{cam}_to_world']); rows=[]
    with (folder/f'{cam}_raw_tracks.csv').open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            try: xy=project([[float(r['foot_x']),float(r['foot_y'])]],H)[0]
            except ValueError: continue
            if not np.isfinite(xy).all(): continue
            # 축구장 실제 크기
            L, W = cal['soccer_dimensions_m']

            # 변환된 실제 좌표
            X, Y = xy
            # 축구장 외부 객체 제외
            if not (0 <= X <= L and 0 <= Y <= W):
             continue
            rows.append(dict(camera=cam,key=r['local_key'],t=float(r['timestamp'])+offset,x=float(xy[0]),y=float(xy[1]),confidence=float(r['confidence']),kept=int(r['is_kept'])))
    with (folder/'detection_stats.csv').open(newline='',encoding='utf-8') as f: times=[float(r['timestamp'])+offset for r in csv.DictReader(f)]
    if not times: raise ValueError(f'No processed frames for {cam}')
    return rows,(min(times),max(times)),meta
