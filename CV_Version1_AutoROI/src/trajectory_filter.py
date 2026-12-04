"""Offline constant-velocity Kalman filter + RTS smoother, separate long gaps."""
from collections import defaultdict
import numpy as np

def smooth(rows,fps,max_gap=.5,measurement_std=.35,accel_std=3.,rts=True,max_speed=None,
           occlusion_links=(),occlusion_gap=2.):
    groups=defaultdict(list)
    for r in rows: groups[r['global_id']].append(r)
    out=[]; dt=1/fps
    H=np.eye(4)[:2]
    confirmed = set(occlusion_links)
    for gid,rs in groups.items():
        rs.sort(key=lambda r:r['frame']); segments=[]
        occluded_frames = set()
        for r in rs:
            if not segments:
                segments.append([])
            else:
                previous = segments[-1][-1]
                gap = r['timestamp']-previous['timestamp']
                pair = previous.get('local_key'),r.get('local_key')
                bridged = pair in confirmed and gap<=occlusion_gap+dt+1e-9
                if bridged:
                    occluded_frames.update(range(previous['frame']+1,r['frame']))
                elif gap>max_gap+1e-9:
                    segments.append([])
            segments[-1].append(r)
        for si,seg in enumerate(segments):
            by={r['frame']:r for r in seg}; first,last=seg[0]['frame'],seg[-1]['frame']; x=np.array([seg[0]['x_raw'],seg[0]['y_raw'],0.,0.]); P=np.diag([measurement_std**2]*2+[25.]*2)
            steps = np.interp(np.arange(first,last+1),[r['frame'] for r in seg],[r['timestamp'] for r in seg])
            xf=[]; pf=[]; xp=[]; pp=[]; transitions=[]; rejected=set()
            for k in range(first,last+1):
                i=k-first
                step=steps[i]-steps[i-1] if i else dt
                if step<=0:
                    raise ValueError(f'Non-increasing timestamps for global ID {gid}')
                F=np.array([[1,0,step,0],[0,1,0,step],[0,0,1,0],[0,0,0,1.]])
                A=np.array([[step**2/2,0],[0,step**2/2],[step,0],[0,step]])
                Q=accel_std**2*A@A.T+np.eye(4)*1e-9
                transitions.append(F)
                if k!=first: x=F@x; P=F@P@F.T+Q
                xp.append(x.copy()); pp.append(P.copy())
                if k in by:
                    r=by[k]; y=np.array([r['x_raw'],r['y_raw']])-H@x
                    noise = np.eye(2) * max(measurement_std, r.get('position_uncertainty', 0))**2
                    S=H@P@H.T+noise
                    plausible_speed = max_speed is None or np.linalg.norm(y) <= max_speed * step + 3 * np.sqrt(np.trace(S))
                    if (float(y@np.linalg.solve(S,y))<=16 and plausible_speed) or k==first:
                        K=np.linalg.solve(S,H@P).T; x=x+K@y; M=np.eye(4)-K@H; P=M@P@M.T+K@noise@K.T
                    else: rejected.add(k)
                xf.append(x.copy()); pf.append(P.copy())
            xs=np.array(xf)
            if rts:
                for i in range(len(xs)-2,-1,-1):
                    C=np.linalg.solve(pp[i+1],transitions[i+1]@pf[i]).T
                    xs[i]=xf[i]+C@(xs[i+1]-xp[i+1])
            for i,k in enumerate(range(first,last+1)):
                r=dict(by[k]) if k in by else dict(frame=k,timestamp=steps[i],global_id=gid,x_raw='',y_raw='',camera='',local_key='',confidence='',observed=0)
                if k in occluded_frames:
                    r['prediction_reason'] = 'reconnected_occlusion'
                x,y,vx,vy=xs[i]; speed=float(np.hypot(vx,vy)); r.update(segment=si,x_m=x,y_m=y,vx_mps=vx,vy_mps=vy,speed_mps=speed,direction_deg=float(np.degrees(np.arctan2(vy,vx))) if speed>.15 else '',status='rejected' if k in rejected else 'measured' if k in by else 'interpolated'); out.append(r)
    return sorted(out,key=lambda r:(r['frame'],r['global_id']))
