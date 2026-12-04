from collections import defaultdict
import cv2,numpy as np
from global_tracker import associate

def merge(rows,start,end,fps,polygon,gate=1.2):
    frames=defaultdict(list); n=int(np.floor((end-start)*fps+1e-8))+1
    # nearest observation per local track per output time bin; no fabricated long gaps
    best={}
    for r in rows:
        k=round((r['t']-start)*fps)
        if not 0<=k<n: continue
        d=abs(r['t']-(start+k/fps)); key=(k,r['key'])
        if d<=.5/fps+1e-8 and (key not in best or d<best[key][0]): best[key]=(d,r)
    for (k,_),(_,r) in best.items(): frames[k].append(r)
    poly=np.asarray(polygon,np.float32)
    overlap={k:[r for r in g if cv2.pointPolygonTest(poly,(r['x'],r['y']),True)>=-2*gate] for k,g in frames.items()}
    mapping,links=associate(overlap,gate)
    for r in rows:
        if r['key'] not in mapping: mapping[r['key']]=max(mapping.values(),default=0)+1
    output=[]
    for k,g in sorted(frames.items()):
        groups=defaultdict(list)
        for r in g: groups[mapping[r['key']]].append(r)
        for gid,rs in groups.items():
            kept=[r for r in rs if r['kept']]
            if not kept: continue
            # Prefer zoom when both observations are accepted. Retain one point only.
            r=max(kept,key=lambda r:(r['camera']=='zoom',r['confidence']))
            output.append(dict(frame=k,timestamp=start+k/fps,global_id=gid,x_raw=r['x'],y_raw=r['y'],camera=r['camera'],local_key=r['key'],confidence=r['confidence'],observed=1))
    return output,mapping,links,n
