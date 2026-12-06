"""Reprocess legacy pixel tracks with a shared world ROI and auditable matching."""
import csv
from collections import defaultdict
from functools import lru_cache

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from calibration import BASE
from field_geometry import analysis_boundary, dimensions
from world_homography import load_json


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=()):
    fields = list(dict.fromkeys([*fields, *(k for r in rows for k in r)]))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def synchronization(config, override):
    events = config['sync_events']
    if config['same_capture'] is False:
        raise ValueError('Videos show different events. Run with --mode singles.')
    scale = 1.
    offset = config['zoom_offset_s']
    if events:
        z = np.array([x['zoom_s'] for x in events])
        w = np.array([x['wide_s'] for x in events])
        if not np.isfinite([z,w]).all():
            raise ValueError('Synchronization events must be finite')
        if len(z) >= 2 and np.ptp(z) >= 5:
            scale, offset = map(float,np.polyfit(z,w,1))
        else:
            offset = float(np.mean(w-z))
        if scale <= 0:
            raise ValueError('Synchronization events are inconsistent')
    if override is not None:
        scale, offset = 1., override
    if not np.isfinite([scale,offset]).all():
        raise ValueError('Synchronization parameters must be finite')
    residuals = [x['wide_s']-(scale*x['zoom_s']+offset) for x in events]
    return dict(scale=scale, offset_s=offset, event_residuals_s=residuals,
                verified_by_event=bool(events and max(map(abs,residuals))<=.05),
                drift_estimated=bool(len(events)>=2 and np.ptp(z)>=5 and override is None),
                source='cli' if override is not None else 'manual_events' if events else 'initial_estimate')


def extract_appearance(rows, source_path):
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open appearance source: {source_path}')
    grouped = defaultdict(list)
    for r in rows:
        if r['frame_id'] % 5 == 0:
            grouped[r['frame_id']].append(r)
    try:
        for frame_id in range(max(grouped,default=-1)+1):
            if frame_id not in grouped:
                if not cap.grab():
                    break
                continue
            ok,frame = cap.read()
            if not ok:
                break
            for r in grouped[frame_id]:
                x0,y0,x1,y1 = r['box']
                w,h = x1-x0,y1-y0
                x0,x1 = np.clip([int(x0+.2*w),int(x0+.8*w)],0,frame.shape[1])
                y0,y1 = np.clip([int(y0+.18*h),int(y0+.53*h)],0,frame.shape[0])
                crop = frame[y0:y1,x0:x1]
                if crop.size < 120:
                    continue
                hsv = cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
                hue,saturation,value = cv2.split(hsv)
                yellow = (hue>=18)&(hue<=39)&(saturation>=85)&(value>=100)
                white = (saturation<=55)&(value>=170)
                hist = cv2.calcHist([hsv],[0,1],None,[8,4],[0,180,0,256]).ravel()
                r.update(yellow_ratio=float(yellow.mean()),white_ratio=float(white.mean()),
                         hsv_hist=' '.join(f'{v:.5f}' for v in hist/hist.sum()))
    finally:
        cap.release()


def transform(cam, cal, sync, config, source=BASE, appearance_source=None):
    folder = source / cam
    meta = load_json(folder / f'{cam}_metadata.json')
    if [meta['width'],meta['height']] != cal['reference_sizes'][cam]:
        raise ValueError(f'{cam}: reference resolution mismatch')
    if not meta['coordinate_system'].startswith('original decoded image pixels'):
        raise ValueError(f'{cam}: expected original decoded image pixels')
    stats = read_csv(folder / 'detection_stats.csv')
    scale, offset = (sync['scale'],sync['offset_s']) if cam=='zoom' else (1.,0.)
    times = dict(sorted((int(r['frame_id']),float(r['timestamp'])*scale+offset) for r in stats))
    if (not times or len(times)!=len(stats) or not np.isfinite(list(times.values())).all()
            or np.any(np.diff(list(times.values()))<=0)):
        raise ValueError(f'{cam}: invalid frame timestamps')
    H = np.asarray(cal[f'H_{cam}_to_world'])
    L,W = cal['soccer_dimensions_m']
    track_bounded = 'track_outer' in cal['regions']
    tolerance = 0 if track_bounded else config['field_tolerance_m']
    roi = np.asarray(cal['zoom_owned'],np.float32)
    field = analysis_boundary(cal)
    rows,rejected = [],[]
    for r in read_csv(folder / f'{cam}_raw_tracks.csv'):
        frame = int(r['frame_id'])
        foot = np.array([float(r[k] or 'nan') for k in ('foot_x','foot_y')])
        raw_time = float(r['timestamp'] or 'nan')
        key = f"{cam}_{r['track_id']}"
        info = dict(camera=cam,key=key,frame_id=frame,timestamp=raw_time,
                    sync_timestamp=times.get(frame,''),foot_x=foot[0],foot_y=foot[1],
                    legacy_kept=r['is_kept'],confidence=float(r['confidence'] or 'nan'))
        if frame not in times or not np.isfinite(raw_time) or abs(times[frame]-(raw_time*scale+offset)) > 1e-6:
            rejected.append(dict(info,reason='timestamp_mismatch'))
            continue
        if (not np.isfinite([*foot,info['confidence']]).all() or not 0<=info['confidence']<=1
                or np.any(foot<0) or np.any(foot>[meta['width'],meta['height']])):
            rejected.append(dict(info,reason='invalid_pixel_or_confidence'))
            continue
        xy1 = H @ np.r_[foot,1]
        if not np.isfinite(xy1).all() or abs(xy1[2]) < 1e-10:
            rejected.append(dict(info,reason='invalid_homogeneous_coordinate'))
            continue
        x,y = map(float,xy1[:2]/xy1[2])
        info.update(x=x,y=y)
        if max(abs(x),abs(y))>10*max(L,W):
            rejected.append(dict(info,reason='extreme_world_coordinate'))
            continue
        if cv2.pointPolygonTest(field,(x,y),True)<-tolerance:
            rejected.append(dict(info,reason='outside_track' if track_bounded else 'outside_soccer_field'))
            continue
        jac = (H[:2,:2]-np.outer([x,y],H[2,:2]))/xy1[2]
        try:
            height = float(r['bbox_height'])
            box = [float(r[k]) for k in ('x1','y1','x2','y2')]
        except (ValueError,TypeError):
            rejected.append(dict(info,reason='invalid_bounding_box'))
            continue
        if (not np.isfinite([height,*box]).all() or height<=0 or box[2]<=box[0]
                or box[3]<=box[1] or not np.isclose(height,box[3]-box[1],rtol=.01,atol=.5)):
            rejected.append(dict(info,reason='invalid_bounding_box'))
            continue
        edge = min(foot[0],meta['width']-foot[0],foot[1],meta['height']-foot[1]) < 12
        uncertainty = float(np.hypot(config['measurement_std_m'][cam],np.linalg.norm(jac)*max(2.,height*.035)))
        if edge:
            uncertainty *= 1.5
        distance = cv2.pointPolygonTest(roi,(x,y),True)
        if not np.isfinite(uncertainty) or uncertainty<=0:
            rejected.append(dict(info,reason='invalid_uncertainty'))
            continue
        eligible = distance<=config['buffer_m'] if cam=='wide' else distance>=-config['buffer_m']
        rows.append(dict(info,t=times[frame],bbox_height=height,position_uncertainty=uncertainty,
                         roi_distance=distance,kept=int(eligible),
                         selection_reason='eligible' if eligible else 'outside_camera_owned_area',
                         team=r.get('team','Unknown'),yellow_ratio=r.get('yellow_ratio',''),
                         white_ratio=r.get('white_ratio',''),hsv_hist=r.get('hsv_hist',''),
                         box=box))
    if appearance_source is not None:
        extract_appearance(rows,appearance_source)
    counts = defaultdict(lambda:np.zeros(3))
    histograms = defaultdict(lambda:np.zeros(32))
    for r in rows:
        try:
            yellow,white = float(r['yellow_ratio']),float(r['white_ratio'])
        except (ValueError,TypeError):
            yellow = white = np.nan
        if 0<=yellow<=1 and 0<=white<=1:
            counts[r['key']] += [yellow,white,1]
        hist = histogram(r['hsv_hist'])
        if hist is not None and hist.size==32:
            histograms[r['key']] += hist
        else:
            r['hsv_hist'] = ''
    for r in rows:
        yellow,white,n = counts[r['key']]
        if n>=5:
            r['team'] = ('Yellow' if yellow/n>.18 and yellow>1.4*white else
                         'White' if white/n>.25 and white>1.4*yellow else 'Unknown')
            r['team_reliable'] = r['team']!='Unknown'
            hist = histograms[r['key']]
            if hist.sum()>0:
                r['hsv_hist'] = ' '.join(f'{v:.5f}' for v in hist/hist.sum())
    return rows,rejected,times,meta,stats


def point(r):
    return np.array([r['x'],r['y']])


@lru_cache(maxsize=4096)
def histogram(value):
    if not value:
        return None
    try:
        values = np.asarray(value.split(),dtype=float)
    except ValueError:
        return None
    total = values.sum()
    if np.isfinite(total) and total>0 and (values>=0).all():
        return values/total


def team_conflict(a,b):
    return (a.get('team_reliable') and b.get('team_reliable')
            and a.get('team')!=b.get('team'))


def appearance_cost(a,b):
    cost = float(a.get('team','Unknown')!='Unknown' and b.get('team','Unknown')!='Unknown'
                 and a['team']!=b['team'])
    ah,bh = histogram(a.get('hsv_hist')),histogram(b.get('hsv_hist'))
    if ah is not None and bh is not None and ah.shape==bh.shape:
        cost = max(cost,float(np.abs(ah-bh).sum()/2))
    return cost


def velocity(rows, tail):
    end = (rows[max(0,len(rows)-6)],rows[-1]) if tail else (rows[0],rows[min(5,len(rows)-1)])
    dt = end[1]['t']-end[0]['t']
    if not .025<=dt<=.5:
        return np.zeros(2)
    v = (point(end[1])-point(end[0]))/dt
    return v if np.linalg.norm(v)<=10 else np.zeros(2)


def assign_unambiguous(cost, margin):
    if not cost.size:
        return
    # Do not sacrifice a clear mutual best match to force another row to match.
    remaining = cost.copy()
    for i,j in enumerate(cost.argmin(axis=1)):
        value = cost[i,j]
        if value>=1e5 or cost[:,j].argmin()!=i:
            continue
        other = min(np.delete(cost[i],j).min(initial=1e6),np.delete(cost[:,j],i).min(initial=1e6))
        if other-value>=margin:
            yield i,j,float(value),False
            remaining[i,:] = remaining[:,j] = 1e6
    for i,j in zip(*linear_sum_assignment(remaining)):
        if remaining[i,j]<1e5:
            yield i,j,float(remaining[i,j]),True


def endpoint_motion(rows, tail):
    samples = rows[-8:] if tail else rows[:8]
    times = np.array([r['t'] for r in samples])
    times -= times[-1] if tail else times[0]
    positions = np.array([point(r) for r in samples])
    i,j = np.triu_indices(len(samples),1)
    separated = times[j]-times[i]>=.06
    if len(samples)<4 or not separated.any():
        return None
    i,j = i[separated],j[separated]
    speed = np.median((positions[j]-positions[i])/(times[j]-times[i])[:,None],axis=0)
    intercept = np.median(positions-times[:,None]*speed,axis=0)
    return intercept,speed


def recovery_cost(aa,bb,motions,dt,long_gap):
    tail,head = aa[-1],bb[0]
    if not aa[0]['t'] < head['t'] or not tail['t'] < bb[-1]['t']:
        return None
    if dt< -1e-6 or dt>long_gap or any(m is None for m in motions):
        return None
    overlap = dt<=1e-6
    if overlap and (aa[-2]['t']>=head['t'] or bb[1]['t']<=tail['t']):
        return None
    (a,v),(b,u) = motions
    if max(np.linalg.norm(v),np.linalg.norm(u))>9:
        return None
    appearance = appearance_cost(tail,head)
    if not overlap and (not tail['hsv_hist'] or not head['hsv_hist'] or appearance>.40):
        return None
    radius = 1.4 if overlap else .7+.55*dt
    if overlap and tail['hsv_hist'] and head['hsv_hist'] and appearance<=.15:
        uncertainty = np.hypot(tail.get('position_uncertainty',0),head.get('position_uncertainty',0))
        radius += min(1.1,1.3*uncertainty)
    # Check predictions from both sides so crossing trajectories cannot pass on proximity alone.
    error = max(np.linalg.norm(a+v*dt-b),np.linalg.norm(b-u*dt-a))
    change = np.linalg.norm(v-u)
    if error>radius or change>2.5 or (overlap and np.linalg.norm(point(tail)-point(head))>1.6):
        return None
    cost = error/radius+.18*change/2.5+.25*appearance
    return cost, 'one_frame_overlap' if overlap else 'long_gap'


def track_ring():
    """Outer and inner running-track polygons, or None when the site has no track."""
    track = dimensions().get('running_track')
    if not track:
        return None
    return tuple(np.asarray(track[k],np.float32) for k in ('outer_m','inner_m'))


def on_track(r, ring):
    xy = (float(r['x']),float(r['y']))
    return (cv2.pointPolygonTest(ring[0],xy,False)>=0
            and cv2.pointPolygonTest(ring[1],xy,False)<0)


def track_gap_cost(aa,bb,motions,dt,options):
    """Join Wide-only running-track fragments split by short detector misses.

    Far track users are small and partly hidden by the fence, so the detector
    drops them for a few frames. The gate grows with the gap, and the caller
    still refuses ambiguous candidates.
    """
    if not 1e-6<dt<=options.get('gap_s',1.5):
        return None
    # Fragments too short for a velocity estimate are treated as standing still.
    still = lambda r:(point(r),np.zeros(2))
    (a,v),(b,u) = (motions[0] or still(aa[-1])),(motions[1] or still(bb[0]))
    if max(np.linalg.norm(v),np.linalg.norm(u))>9:
        return None
    radius = options.get('gate_m',1.0)+options.get('gate_m_per_s',1.2)*dt
    error = max(np.linalg.norm(a+v*dt-b),np.linalg.norm(b-u*dt-a))
    if error>radius or np.linalg.norm(b-a)>9*dt+radius:
        return None
    appearance = appearance_cost(aa[-1],bb[0])
    return error/radius+.15*min(np.linalg.norm(v-u)/4,1)+.1*appearance, 'track_gap'


def stitch(rows,gap,long_gap=2.0,track=None):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['key']].append(r)
    keys = sorted(grouped)
    for observations in grouped.values():
        observations.sort(key=lambda r:r['t'])
    velocities = {k:(velocity(grouped[k],False),velocity(grouped[k],True)) for k in keys}
    motion = {k:(endpoint_motion(grouped[k],False),endpoint_motion(grouped[k],True)) for k in keys}
    cost = np.full((len(keys),len(keys)),1e6)
    methods = {}
    records = []
    ring = track_ring() if track else None
    for i,a in enumerate(keys):
        aa = grouped[a]
        for j,b in enumerate(keys):
            bb = grouped[b]
            dt = bb[0]['t']-aa[-1]['t']
            if a==b or aa[-1]['camera']!=bb[0]['camera']:
                continue
            if team_conflict(aa[-1],bb[0]):
                continue
            if (ring is not None and dt>1e-6 and on_track(aa[-1],ring) and on_track(bb[0],ring)):
                joined = track_gap_cost(aa,bb,(motion[a][1],motion[b][0]),dt,track)
                if joined is not None:
                    cost[i,j],methods[i,j] = joined[0],(joined[1],dt)
                    continue
            if not 1e-6<dt<=gap:
                recovery = recovery_cost(aa,bb,(motion[a][1],motion[b][0]),dt,long_gap)
                if recovery is not None:
                    value,method = recovery
                    cost[i,j] = value + .12
                    methods[i,j] = (method,dt)
                continue
            v,u = velocities[a][1],velocities[b][0]
            disp = point(bb[0])-point(aa[-1])
            distance = np.linalg.norm(disp-v*dt)
            if np.linalg.norm(disp)>9*dt+.4 or distance>.55+1.2*dt:
                continue
            cost[i,j] = distance/(.55+1.2*dt)+.15*min(np.linalg.norm(v-u)/4,1)+.1*dt/gap+.1*appearance_cost(aa[-1],bb[0])
            methods[i,j] = ('short_gap',dt)
    predecessor = {}
    for i,j,value,ambiguous in assign_unambiguous(cost,.24):
        method,dt = methods[i,j]
        records.append(dict(before=keys[i],after=keys[j],cost=value,ambiguous=int(ambiguous),
                            method=method,gap_s=dt))
        if not ambiguous:
            predecessor[keys[j]]=keys[i]
    chain = {}
    for key in keys:
        root = key
        while root in predecessor:
            root = predecessor[root]
        chain[key] = root
    return chain,records


def bins(rows,start,end,fps,chain):
    frames = defaultdict(dict)
    ties = defaultdict(list)
    n = int(np.floor((end-start)*fps+1e-8))+1
    for r in rows:
        if not r['kept']:
            continue
        k = round((r['t']-start)*fps)
        if 0<=k<n:
            key = chain[r['key']]
            d = abs(r['t']-(start+k/fps))
            previous = frames[k].get(key)
            if previous is None or d < previous[0]:
                frames[k][key]=(d,r)
            if previous is not None and previous[1]['key']!=r['key'] and abs(previous[1]['t']-r['t'])<1e-6:
                ties[k,key].extend((previous[1],r))
    for (k,key),options in ties.items():
        d,current = frames[k][key]
        options = [r for r in options if abs(r['t']-current['t'])<1e-6]
        if not options:
            continue
        neighbors = [frames.get(j,{}).get(key) for j in (k-1,k+1)]
        if all(neighbors):
            before,after = (item[1] for item in neighbors)
            span = after['t']-before['t']
            expected = point(before)+(point(after)-point(before))*((current['t']-before['t'])/span)
            best = min(options,key=lambda r:(np.linalg.norm(point(r)-expected),-r['confidence']))
        else:
            best = max(options,key=measurement_quality)
        frames[k][key] = (d,best)
    return {k:[dict(r,chain=key) for key,(_,r) in g.items()] for k,g in frames.items()},n


def export_row(r,k,t,gid,match_confidence=0,position=None,uncertainty=None):
    x,y = position if position is not None else point(r)
    return dict(frame=k,timestamp=t,global_id=gid,x_raw=x,y_raw=y,camera=r['camera'],
                local_key=r['key'],confidence=r['confidence'],observed=1,team=r['team'],
                position_uncertainty=uncertainty if uncertainty is not None else r['position_uncertainty'],
                match_confidence=match_confidence,source_timestamp=r['timestamp'],
                foot_x=r['foot_x'],foot_y=r['foot_y'])


def zoom_boxes_overlap(a, b):
    a, b = np.asarray(a['box']), np.asarray(b['box'])
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    return np.prod(overlap) >= .20 * min(np.prod(a[2:]-a[:2]), np.prod(b[2:]-b[:2]))


def split_cost(profile, current):
    """Use appearance and short-horizon motion to compare two split assignments."""
    last, motion = profile
    if team_conflict(last,current):
        return np.inf
    dt = current['t']-last['t']
    cost = .5*appearance_cost(last,current)
    if 0<=dt<=.6 and motion is not None:
        origin,v = motion
        if np.linalg.norm(v)<=10:
            error = np.linalg.norm(point(current)-(origin+dt*v))
            if error>1.2+3*dt:
                return np.inf
            cost += error
    return cost


def reassign(aliases, updates, observed_frames):
    """Verify that the proposed labels remain unique at every measured frame."""
    proposed = aliases | updates
    targets = set(updates.values())
    occupied = defaultdict(set)
    for raw in proposed.keys() | targets:
        gid = proposed.get(raw,raw)
        if gid in targets:
            frames = observed_frames[raw]
            if not occupied[gid].isdisjoint(frames):
                return False
            occupied[gid].update(frames)
    aliases.update(updates)
    return True


def retain_overlapping_tracks(final, merged, rows, mapping, start, fps, frame_count):
    """Resolve short, uniquely supported two-person occlusions in the final timeline."""
    if not frame_count:
        return []
    end = start+(frame_count-1)/fps
    local, _ = bins((r for r in rows if r['key'] in mapping),start,end,fps,{key:key for key in mapping})
    measured, output = defaultdict(dict),defaultdict(dict)
    observed_frames = defaultdict(set)
    first, last = {},{}
    for r in merged:
        frame,gid = r['frame'],r['global_id']
        measured[frame][gid] = r
        observed_frames[gid].add(frame)
        first[gid] = min(frame,first.get(gid,frame))
        last[gid] = max(frame,last.get(gid,frame))
    for r in final:
        output[r['frame']][r['global_id']] = r

    stable_frames = max(2,int(np.ceil(.30*fps)))
    split_frames = max(2,round(.15*fps))
    horizon = max(split_frames,round(2.*fps))
    aliases, groups, history = {},{},{}
    for frame in range(frame_count):
        obs = measured[frame]
        # Only boxes from the selected camera can initiate a shared marker.
        samples = {}
        for r in local.get(frame,[]):
            raw = mapping[r['key']]
            if raw in obs and obs[raw].get('local_key',r['key'])==r['key']:
                samples[raw] = r
        visible = {aliases.get(raw,raw):raw for raw in obs}
        for pair, state in list(groups.items()):
            if frame-state['start']>horizon or frame-state['seen']>stable_frames:
                del groups[pair]

        occupied = {gid for pair in groups for gid in pair}
        missing = [gid for gid,h in history.items() if gid not in visible and gid not in occupied
                   and h[-1]['frame']==frame-1 and len(h)>=stable_frames]
        contacts = []
        for anchor,raw in visible.items():
            h = history.get(anchor,[])
            if anchor in occupied or len(h)<stable_frames or h[-1]['frame']!=frame-1:
                continue
            previous = h[-1]
            current = np.array([obs[raw]['x_raw'],obs[raw]['y_raw']])
            if np.linalg.norm(current-point(previous))>1.2:
                continue
            for hidden in missing:
                other = history[hidden][-1]
                if (other['camera']==previous['camera'] and zoom_boxes_overlap(previous,other)
                        and np.linalg.norm(point(other)-point(previous))<=.75):
                    contacts.append((anchor,hidden))
        for pair in contacts:
            if any(sum(gid in contact for contact in contacts)>1 for gid in pair):
                continue
            profiles = {gid:(history[gid][-1],endpoint_motion(history[gid],True)) for gid in pair}
            groups[pair] = dict(start=frame,seen=frame,profiles=profiles,pending=None,count=0)
            occupied.update(pair)

        options, claims = {},defaultdict(int)
        for pair,state in list(groups.items()):
            seen = [gid for gid in pair if gid in visible]
            if len(seen)==2:
                # Both original sources are independently measured again.
                a,b = pair
                sa,sb = visible[a],visible[b]
                if sa in samples and sb in samples:
                    profiles = state['profiles']
                    direct = split_cost(profiles[a],samples[sa])+split_cost(profiles[b],samples[sb])
                    swapped = split_cost(profiles[b],samples[sa])+split_cost(profiles[a],samples[sb])
                    if swapped+.5<direct:
                        reassign(aliases,{sa:b,sb:a},observed_frames)
                del groups[pair]
                continue
            if not seen:
                state.update(pending=None,count=0)
                continue
            anchor = seen[0]
            hidden = next(gid for gid in pair if gid!=anchor)
            old_source = state['profiles'][hidden][0]['source_id']
            source = visible[anchor]
            state['seen'] = frame
            choices = []
            for raw in obs:
                if raw==source or aliases.get(raw,raw) in occupied or raw in aliases:
                    continue
                continuing = state['pending']==(source,raw)
                if not continuing and not (state['start']<=first[raw] and frame-first[raw]<stable_frames):
                    continue
                if not observed_frames[raw].isdisjoint(observed_frames[old_source]):
                    continue
                distance = np.hypot(obs[raw]['x_raw']-obs[source]['x_raw'],
                                    obs[raw]['y_raw']-obs[source]['y_raw'])
                if distance>1.2 and not (continuing and distance<=1.2+10*state['count']/fps):
                    continue
                if source not in samples or raw not in samples:
                    continue
                profiles = state['profiles']
                direct = split_cost(profiles[anchor],samples[source])+split_cost(profiles[hidden],samples[raw])
                swapped = split_cost(profiles[hidden],samples[source])+split_cost(profiles[anchor],samples[raw])
                if np.isfinite(min(direct,swapped)):
                    choices.append((raw,swapped+.5<direct,distance))
                    claims[raw] += 1
            options[pair] = (source,anchor,hidden,old_source,choices)

        markers = {}
        for pair,(source,anchor,hidden,old_source,choices) in options.items():
            state = groups[pair]
            if len(choices)==1 and claims[choices[0][0]]==1:
                raw,swap,distance = choices[0]
                candidate = (source,raw)
                state['count'] = state['count']+1 if state['pending']==candidate else 1
                state['pending'] = candidate
                updated = {source:hidden,raw:anchor} if swap else {source:anchor,raw:hidden}
                updated[old_source] = updated[raw]
                if state['count']>=split_frames and distance>.15 and reassign(aliases,updated,observed_frames):
                    # Keep unrelated measurements until a unique recovery is confirmed.
                    for earlier in range(first[raw],frame):
                        output[earlier].pop(raw,None)
                    del groups[pair]
                    continue
            else:
                state.update(pending=None,count=0)
            markers[source] = (anchor,hidden,state['profiles'][hidden][0].get('team','Unknown'))

        rendered = {}
        for raw,r in output[frame].items():
            if first.get(raw)==last.get(raw) and r.get('confidence',0)<.5:
                continue
            gid = aliases.get(raw,raw)
            if gid not in rendered or raw in obs:
                rendered[gid] = r if gid==raw else dict(r,global_id=gid,recovered_from=raw)
        for source,(anchor,hidden,team) in markers.items():
            if anchor not in rendered:
                continue
            marker = rendered[anchor]
            rendered[anchor] = dict(marker,overlap_ids=tuple(sorted((anchor,hidden))))
            rendered[hidden] = dict(frame=frame,timestamp=marker['timestamp'],global_id=hidden,
                                    segment=marker.get('segment',0),x_m=marker['x_m'],y_m=marker['y_m'],
                                    x_raw='',y_raw='',camera='',local_key='',confidence='',team=team,
                                    vx_mps='',vy_mps='',speed_mps='',direction_deg='',observed=0,
                                    status='occluded_overlap',occluded_by=anchor)
        output[frame] = rendered
        for raw,r in samples.items():
            gid = aliases.get(raw,raw)
            h = history.get(gid,[])
            if h and (h[-1]['frame']!=frame-1 or h[-1]['camera']!=r['camera']):
                h = []
            history[gid] = (h+[dict(r,frame=frame,source_id=raw)])[-max(stable_frames,8):]
    return [r for frame in sorted(output) for r in output[frame].values()]


class TrackGroups:
    """Join tracklets only when every member is compatible with the entire group."""

    def __init__(self, chain, rows, start, fps, frame_count):
        self.root = {key:key for key in chain.values()}
        self.members = {key:{key} for key in self.root}
        self.frames = {key:defaultdict(dict) for key in self.root}
        self.teams = {key:set() for key in self.root}
        for r in rows:
            frame = round((r['t']-start)*fps)
            if 0<=frame<frame_count:
                key = chain[r['key']]
                self.frames[key][r['camera']][frame] = r
                if r.get('team_reliable'):
                    self.teams[key].add(r['team'])

    def join(self, a, b):
        left,right = sorted((self.root[a],self.root[b]))
        if left==right:
            return True
        if len(self.teams[left] | self.teams[right])>1:
            return False
        for cam, occupied in self.frames[right].items():
            existing = self.frames[left][cam]
            if existing.keys() & occupied.keys():
                return False
            if existing:
                timeline = sorted((existing | occupied).items())
                for (i,a),(j,b) in zip(timeline,timeline[1:]):
                    if (i in existing)!=(j in existing):
                        slack = min(2.,measurement_sigma(a)+measurement_sigma(b))
                        if np.linalg.norm(point(a)-point(b))>10*(b['t']-a['t'])+slack:
                            return False
        for key in self.members[right]:
            self.root[key] = left
        self.members[left].update(self.members.pop(right))
        self.teams[left].update(self.teams.pop(right))
        for cam, occupied in self.frames.pop(right).items():
            self.frames[left][cam].update(occupied)
        return True


def measurement_sigma(r):
    sigma = r['position_uncertainty']
    return max(.05,sigma) if np.isfinite(sigma) and sigma>=0 else np.inf


def measurement_quality(r):
    return max(.05,r['confidence'])/measurement_sigma(r)**2


def aligned_point(row, timestamp, velocities):
    v = velocities.get((row['chain'],row['t']))
    dt = timestamp-row['t']
    if v is None or abs(dt)>.1:
        return point(row)
    return point(row)+dt*v


def combine(rows,start,end,fps,config):
    chain,stitched = stitch(rows,config['tracklet_gap_s'],config.get('tracklet_long_gap_s',2.0),
                            config.get('track_stitch'))
    frames,n = bins(rows,start,end,fps,chain)
    temporal = defaultdict(list)
    for k,rs in sorted(frames.items()):
        for r in rs:
            temporal[r['chain']].append(r)
    local_velocity = {}
    for key, observations in temporal.items():
        for i,r in enumerate(observations):
            a,b = observations[max(0,i-3)],observations[min(i+3,len(observations)-1)]
            dt = b['t']-a['t']
            if .05<=dt<=.5 and b is not a:
                v = (point(b)-point(a))/dt
                if np.linalg.norm(v)<=10:
                    local_velocity[key,r['t']] = v
    votes, opportunities = defaultdict(dict),defaultdict(set)
    buffer_m = config['buffer_m']
    ambiguous = []
    gate = config['association_gate_m']
    for k,rs in frames.items():
        wide = [r for r in rs if r['camera']=='wide' and abs(r['roi_distance'])<=buffer_m]
        zoom = [r for r in rs if r['camera']=='zoom' and abs(r['roi_distance'])<=buffer_m]
        cost = np.full((len(wide),len(zoom)),1e6)
        for i,w in enumerate(wide):
            for j,z in enumerate(zoom):
                key = w['chain'],z['chain']
                opportunities[key].add(k)
                if team_conflict(w,z):
                    continue
                sigma = np.hypot(measurement_sigma(w),measurement_sigma(z))
                if not np.isfinite(sigma):
                    continue
                radius = np.clip(2*sigma,.6*gate,gate)
                target = start+k/fps
                distance = np.linalg.norm(aligned_point(w,target,local_velocity)
                                          - aligned_point(z,target,local_velocity))
                if distance>radius:
                    continue
                v,u = (local_velocity.get((r['chain'],r['t'])) for r in (w,z))
                motion = min(np.linalg.norm(v-u)/4,1) if v is not None and u is not None else .5
                cost[i,j] = (distance/radius+.12*motion+.1*appearance_cost(w,z)
                             +.08*(2-w['confidence']-z['confidence'])+.05*abs(z['t']-w['t'])*fps
                             +.05*min(sigma/gate,2))
        for i,j,value,unclear in assign_unambiguous(cost,.23):
            key = wide[i]['chain'],zoom[j]['chain']
            if unclear:
                ambiguous.append(dict(frame=k,wide=key[0],zoom=key[1],cost=value,reason='close_alternative'))
            else:
                votes[key][k] = value
    associations = TrackGroups(chain,rows,start,fps,n)
    links, confidence_by_chain = [],defaultdict(float)
    for (w,z), evidence in sorted(votes.items(),key=lambda item:-len(item[1])):
        support = len(evidence)
        window = opportunities[w,z]
        ratio = support/len(window)
        competitor = max((len(window.intersection(other)) for (a,b),other in votes.items()
                          if (a==w) != (b==z)),default=0)
        cost_mean = float(np.mean(list(evidence.values())))
        confidence = ratio*max(0,1-cost_mean)
        accepted = (support>=4 and ratio>=.60 and confidence>=.10
                    and competitor<.65*support and associations.join(w,z))
        links.append(dict(wide=w,zoom=z,votes=support,opportunities=len(window),
                          cost=cost_mean,accepted=int(accepted),match_confidence=confidence))
        if accepted:
            for key in (w,z):
                confidence_by_chain[key] = max(confidence_by_chain[key],confidence)
        else:
            ambiguous.append(dict(wide=w,zoom=z,reason='insufficient_or_conflicting_support'))
    # An incoming and outgoing handoff are separate events even on the same chain.
    chains = sorted(temporal)
    cost = np.full((len(chains),len(chains)),1e6)
    for i, before in enumerate(chains):
        a = temporal[before]
        for j, after in enumerate(chains):
            b = temporal[after]
            tail,head = a[-1],b[0]
            dt = head['t']-tail['t']
            if (tail['camera']==head['camera'] or len(a)<5 or len(b)<5
                    or not .025<dt<=config['tracklet_gap_s'] or team_conflict(tail,head)):
                continue
            d0,d1 = tail['roi_distance'],head['roi_distance']
            if max(abs(d0),abs(d1))>buffer_m:
                continue
            trend = d1-d0 if tail['camera']=='wide' else d0-d1
            if trend<=.1:
                continue
            motion_a,motion_b = endpoint_motion(a,True),endpoint_motion(b,False)
            if motion_a is None or motion_b is None:
                continue
            pos,v = motion_a
            dest,u = motion_b
            distance = max(np.linalg.norm(pos+v*dt-dest),np.linalg.norm(dest-u*dt-pos))
            if distance<.65 and max(np.linalg.norm(v),np.linalg.norm(u))<9 and np.linalg.norm(v-u)<3:
                cost[i,j] = distance/.65+.15*np.linalg.norm(v-u)/3+.1*appearance_cost(tail,head)
    for i,j,value,unclear in assign_unambiguous(cost,.30):
        w,z = chains[i],chains[j]
        if temporal[w][0]['camera']=='zoom':
            w,z = z,w
        accepted = not unclear and value<.65 and associations.join(w,z)
        confidence = .5*max(0,1-value)
        links.append(dict(wide=w,zoom=z,votes=0,opportunities=0,cost=value,
                          accepted=int(accepted),match_confidence=confidence,method='handoff'))
        if accepted:
            for key in (w,z):
                confidence_by_chain[key] = max(confidence_by_chain[key],confidence)
        else:
            ambiguous.append(dict(wide=w,zoom=z,reason='uncertain_handoff'))
    ids = {key:i+1 for i,key in enumerate(sorted(associations.members))}
    mapping = {key:ids[associations.root[root]] for key,root in chain.items()}
    duplicates,output = [],[]
    last_source = {}
    for k,rs in sorted(frames.items()):
        groups = defaultdict(list)
        for r in rs:
            distance = r['roi_distance']
            if r['camera']=='wide' and distance>buffer_m:
                continue
            if r['camera']=='zoom' and distance<-buffer_m:
                continue
            groups[mapping[r['key']]].append(r)
        for gid,group in groups.items():
            # Exclusive-area observations have priority. Within the buffer keep
            # the previous primary source while its precision is comparable.
            exclusive = [r for r in group if abs(r['roi_distance'])>buffer_m]
            pool = exclusive or group
            selected = max(pool,key=measurement_quality)
            previous = last_source.get(gid)
            for r in pool:
                if previous==(k-1,r['camera']) and measurement_quality(r)>=.8*measurement_quality(selected):
                    selected = r
                    break
            last_source[gid] = (k,selected['camera'])
            target = start+k/fps
            match = max(confidence_by_chain[r['chain']] for r in group)
            row = export_row(selected,k,target,gid,match)
            if len(group)==2:
                other = next(r for r in group if r is not selected)
                positions = [aligned_point(r,target,local_velocity) for r in group]
                distance = float(np.linalg.norm(positions[0]-positions[1]))
                weights = list(map(measurement_quality,group))
                fused = not exclusive and distance<=gate and min(weights)>0
                duplicates.append(dict(frame=k,global_id=gid,selected=selected['key'],
                                       alternative=other['key'],distance_m=distance,fused=int(fused)))
                if fused:
                    row['x_raw'],row['y_raw'] = np.average(positions,axis=0,weights=weights)
                    row.update(position_uncertainty=max(min(map(measurement_sigma,group)),distance/2),
                               fused_local_key=other['key'],fused_source_timestamp=other['timestamp'])
            output.append(row)
    return output,n,mapping,links,stitched,ambiguous,duplicates
