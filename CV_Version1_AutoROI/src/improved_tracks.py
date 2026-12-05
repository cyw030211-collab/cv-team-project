"""Reprocess legacy pixel tracks with a shared world ROI and auditable matching."""
import csv
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from calibration import BASE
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
    times = {int(r['frame_id']):float(r['timestamp'])*scale+offset for r in stats}
    if not times or not np.isfinite(list(times.values())).all() or np.any(np.diff(list(times.values())) <= 0):
        raise ValueError(f'{cam}: invalid frame timestamps')
    H = np.asarray(cal[f'H_{cam}_to_world'])
    L,W = cal['soccer_dimensions_m']
    tolerance = config['field_tolerance_m']
    roi = np.asarray(cal['zoom_owned'],np.float32)
    field = np.asarray(cal['regions']['soccer'],np.float32)
    rows,rejected = [],[]
    for r in read_csv(folder / f'{cam}_raw_tracks.csv'):
        frame = int(r['frame_id'])
        foot = np.array([float(r['foot_x']),float(r['foot_y'])])
        raw_time = float(r['timestamp'])
        key = f"{cam}_{r['track_id']}"
        info = dict(camera=cam,key=key,frame_id=frame,timestamp=raw_time,
                    sync_timestamp=times.get(frame,''),foot_x=foot[0],foot_y=foot[1],
                    legacy_kept=r['is_kept'],confidence=float(r['confidence']))
        if frame not in times or not np.isfinite(raw_time) or abs(times[frame]-(raw_time*scale+offset)) > 1e-6:
            rejected.append(dict(info,reason='timestamp_mismatch'))
            continue
        if not np.isfinite([*foot,info['confidence']]).all() or np.any(foot<0) or np.any(foot>[meta['width'],meta['height']]):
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
            rejected.append(dict(info,reason='outside_soccer_field'))
            continue
        jac = (H[:2,:2]-np.outer([x,y],H[2,:2]))/xy1[2]
        height = float(r['bbox_height'])
        box = [float(r[k]) for k in ('x1','y1','x2','y2')]
        if not np.isfinite([height,*box]).all() or height<=0 or box[2]<=box[0]:
            rejected.append(dict(info,reason='invalid_bounding_box'))
            continue
        edge = min(foot[0],meta['width']-foot[0],foot[1],meta['height']-foot[1]) < 12
        uncertainty = float(np.hypot(config['measurement_std_m'][cam],np.linalg.norm(jac)*max(2.,height*.035)))
        if edge:
            uncertainty *= 1.5
        distance = cv2.pointPolygonTest(roi,(x,y),True)
        rows.append(dict(info,t=times[frame],bbox_height=height,position_uncertainty=uncertainty,
                         roi_distance=distance,kept=int(cam=='wide' or distance>=-config['buffer_m']),
                         team=r.get('team','Unknown'),yellow_ratio=r.get('yellow_ratio',''),
                         white_ratio=r.get('white_ratio',''),hsv_hist=r.get('hsv_hist',''),
                         box=box))
    if appearance_source is not None:
        extract_appearance(rows,appearance_source)
    counts = defaultdict(lambda:np.zeros(3))
    histograms = defaultdict(lambda:np.zeros(32))
    for r in rows:
        if r['yellow_ratio'] != '' and r['white_ratio'] != '':
            counts[r['key']] += [float(r['yellow_ratio']),float(r['white_ratio']),1]
        if r['hsv_hist']:
            histograms[r['key']] += np.fromstring(r['hsv_hist'],sep=' ')
    for r in rows:
        yellow,white,n = counts[r['key']]
        if n>=5:
            r['team'] = ('Yellow' if yellow/n>.18 and yellow>1.4*white else
                         'White' if white/n>.25 and white>1.4*yellow else 'Unknown')
            hist = histograms[r['key']]
            if hist.sum()>0:
                r['hsv_hist'] = ' '.join(f'{v:.5f}' for v in hist/hist.sum())
    return rows,rejected,times,meta,stats


def point(r):
    return np.array([r['x'],r['y']])


def appearance_cost(a,b):
    cost = float(a['team']!='Unknown' and b['team']!='Unknown' and a['team']!=b['team'])
    if a['hsv_hist'] and b['hsv_hist']:
        ah = np.fromstring(a['hsv_hist'],sep=' ')
        bh = np.fromstring(b['hsv_hist'],sep=' ')
        cost = max(cost,float(np.abs(ah-bh).sum()/2))
    return cost


def velocity(rows, tail):
    end = (rows[max(0,len(rows)-6)],rows[-1]) if tail else (rows[0],rows[min(5,len(rows)-1)])
    dt = end[1]['t']-end[0]['t']
    return (point(end[1])-point(end[0]))/dt if dt>1e-6 else np.zeros(2)


def assign_unambiguous(cost, margin):
    if not cost.size:
        return
    for i,j in zip(*linear_sum_assignment(cost)):
        value = cost[i,j]
        if value >= 1e5:
            continue
        row = np.delete(cost[i],j)
        col = np.delete(cost[:,j],i)
        other = min(row.min(initial=1e6),col.min(initial=1e6))
        yield i,j,float(value),bool(other-value<margin)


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


def stitch(rows,gap,long_gap=2.0):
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
    for i,a in enumerate(keys):
        aa = grouped[a]
        for j,b in enumerate(keys):
            bb = grouped[b]
            dt = bb[0]['t']-aa[-1]['t']
            if a==b or aa[-1]['camera']!=bb[0]['camera']:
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
            best = max(options,key=lambda r:r['confidence']/r['position_uncertainty'])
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


def split_direction_cost(before, after):
    """Compare directions without letting uncertain speeds dominate the assignment."""
    speeds = np.linalg.norm(before)*np.linalg.norm(after)
    direction = 0. if speeds<.25 else 1.-float(np.clip(before@after/speeds,-1.,1.))
    return direction+.2*min(2.,abs(np.linalg.norm(before)-np.linalg.norm(after)))


def retain_overlapping_tracks(final, merged, rows, mapping, start, fps, frame_count):
    """Follow two established IDs through a shared observation and a later split."""
    zoom = [dict(r,kept=1) for r in rows if r['camera']=='zoom' and r['key'] in mapping]
    zoom_frames, _ = bins(zoom,start,start+(frame_count-1)/fps,fps,mapping)
    zoom_frames = {k:{r['chain']:r for r in group} for k,group in zoom_frames.items()}
    measured, output, first_seen = defaultdict(dict), defaultdict(dict), {}
    for r in merged:
        measured[r['frame']][r['global_id']] = r
        first_seen[r['global_id']] = min(first_seen.get(r['global_id'],r['frame']),r['frame'])
    for r in final:
        output[r['frame']][r['global_id']] = r

    # A short fragment next to another player is not enough to establish a second ID.
    confirmation_frames = max(3, int(np.ceil(.30*fps)))
    confirmed, independent_since = {}, {}
    for frame in range(frame_count):
        observations = measured[frame]
        ids = list(observations)
        positions = np.array([[observations[gid]['x_raw'],observations[gid]['y_raw']] for gid in ids])
        if not ids:
            independent_since.clear()
            continue
        distances = np.linalg.norm(positions[:,None]-positions[None,:],axis=2)
        independent = {gid for gid,count in zip(ids,(distances<.75).sum(axis=1)) if count==1}
        independent_since = {gid:independent_since.get(gid,frame) for gid in independent}
        for gid, first in independent_since.items():
            if frame-first+1>=confirmation_frames:
                confirmed.setdefault(gid,frame)

    identities, groups, previous = {}, {}, {}
    history = defaultdict(list)
    for frame in range(frame_count):
        zoom_now = zoom_frames.get(frame,{})
        observations = measured[frame]
        # An observed Wide track can carry the same identity after it leaves the Zoom ROI.
        visible = {identities.get(gid,gid):gid for gid in observations if identities.get(gid,gid) is not None}
        pairs = defaultdict(list)
        disappeared = previous.keys()-visible.keys()
        for missing in disappeared:
            for survivor in previous.keys() & visible.keys():
                a,b = previous[missing],previous[survivor]
                if any(confirmed.get(r['chain'],frame)>=frame for r in (a,b)):
                    continue
                current = observations[visible[survivor]]
                displacement = np.linalg.norm(np.array([current['x_raw'],current['y_raw']])-point(b))
                if (zoom_boxes_overlap(a,b) and np.linalg.norm(point(a)-point(b))<=.75 and displacement<=1.2):
                    pairs[survivor].append(missing)
        counts = defaultdict(int)
        for candidates in pairs.values():
            for gid in candidates:
                counts[gid] += 1
        occupied = {gid for group in groups for gid in group}
        for survivor,candidates in pairs.items():
            if len(candidates)==1 and counts[candidates[0]]==1:
                pair = tuple(sorted((survivor,candidates[0])))
                if not occupied.intersection(pair):
                    motions = {gid:velocity(history[gid],True) if len(history[gid])>=2 else np.zeros(2)
                               for gid in pair}
                    groups[pair] = (motions, point(previous[survivor]))
                    occupied.update(pair)

        split_options = defaultdict(list)
        for pair, (_, shared) in groups.items():
            seen = [gid for gid in pair if gid in visible]
            if len(seen)!=1:
                continue
            survivor = visible[seen[0]]
            for raw_gid,r in observations.items():
                if raw_gid in identities or raw_gid in occupied or first_seen[raw_gid]!=frame:
                    continue
                if confirmed.get(raw_gid,frame_count)>frame+round(.75*fps):
                    continue
                distance = np.linalg.norm(np.array([r['x_raw'],r['y_raw']])-shared)
                a,b = zoom_now.get(raw_gid),zoom_now.get(survivor)
                if distance<=1.2 and (a is None or b is None or zoom_boxes_overlap(a,b) or distance<=.65):
                    split_options[pair].append(raw_gid)

        claimed = defaultdict(int)
        for options in split_options.values():
            for gid in options:
                claimed[gid] += 1
        marker_groups = {}
        for pair,(motions,shared) in list(groups.items()):
            seen = [gid for gid in pair if gid in visible]
            if not seen:
                # Keep the identities available even when there is no position to draw.
                continue
            options = split_options[pair]
            if len(seen)==2:
                sources = [visible[gid] for gid in pair]
            elif len(options)==1 and claimed[options[0]]==1:
                sources = [visible[seen[0]],options[0]]
                if seen[0]!=pair[0]:
                    sources.reverse()
            else:
                raw_gid = visible[seen[0]]
                display = output[frame].get(raw_gid)
                if display is not None:
                    groups[pair] = motions,np.array([display['x_m'],display['y_m']])
                    marker_groups[raw_gid] = pair
                continue

            departures = []
            for raw_gid in sources:
                current = observations[raw_gid]
                future = [measured[k][raw_gid] for k in range(frame+1,min(frame_count,frame+round(.3*fps)+1))
                          if raw_gid in measured[k]]
                end = future[-1] if future else current
                dt = end['timestamp']-current['timestamp']
                origin = np.array([current['x_raw'],current['y_raw']])
                departures.append((np.array([end['x_raw'],end['y_raw']])-origin)/dt if dt>0 else np.zeros(2))
            direct = sum(split_direction_cost(motions[gid],v) for gid,v in zip(pair,departures))
            swapped = sum(split_direction_cost(motions[gid],v) for gid,v in zip(pair,departures[::-1]))
            if swapped+.5<direct:
                sources.reverse()
            # Retire the previous source for either ID before assigning the split.
            for raw_gid, gid in list(identities.items()):
                if gid in pair and raw_gid not in sources:
                    identities[raw_gid] = None
            for gid in pair:
                if gid not in sources and gid not in identities:
                    identities[gid] = None
            identities.update(zip(sources,pair))
            del groups[pair]

        rendered = {}
        for raw_gid,r in output[frame].items():
            gid = identities.get(raw_gid,raw_gid)
            if gid is None or (raw_gid not in identities and raw_gid not in confirmed):
                continue
            if gid!=raw_gid:
                r = dict(r,global_id=gid,recovered_from=raw_gid)
            rendered[gid] = r
        for raw_gid,pair in marker_groups.items():
            gid = identities.get(raw_gid,raw_gid)
            if gid not in rendered:
                continue
            display = rendered[gid]
            hidden = next(member for member in pair if member!=gid)
            rendered[gid] = dict(display,overlap_ids=pair)
            rendered[hidden] = dict(
                display,global_id=hidden,x_raw='',y_raw='',local_key='',confidence='',
                match_confidence='',position_uncertainty='',observed=0,
                status='occluded_overlap',occluded_by=gid,
            )
            rendered[hidden].pop('recovered_from',None)
        output[frame] = rendered
        previous = {}
        for raw_gid,r in zoom_now.items():
            gid = identities.get(raw_gid,raw_gid)
            if gid is None or raw_gid not in observations:
                continue
            previous[gid] = r
            if gid not in occupied:
                history[gid] = (history[gid]+[r])[-max(2,round(.3*fps)):]
    return [r for frame in sorted(output) for r in output[frame].values()]


def combine(rows,start,end,fps,config):
    chain,stitched = stitch(rows,config['tracklet_gap_s'],config.get('tracklet_long_gap_s',2.0))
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
            v = (point(b)-point(a))/dt if 0<dt<=.5 else np.zeros(2)
            local_velocity[key,r['t']] = v if np.linalg.norm(v)<10 else np.zeros(2)
    votes, opportunities = defaultdict(list),defaultdict(int)
    ambiguous = []
    gate = config['association_gate_m']
    for k,rs in frames.items():
        wide = [r for r in rs if r['camera']=='wide' and r['roi_distance']>=-config['buffer_m']]
        zoom = [r for r in rs if r['camera']=='zoom']
        cost = np.full((len(wide),len(zoom)),1e6)
        for i,w in enumerate(wide):
            for j,z in enumerate(zoom):
                key = w['chain'],z['chain']
                opportunities[key]+=1
                dt = z['t']-w['t']
                v,u = local_velocity[key[0],w['t']],local_velocity[key[1],z['t']]
                distance = np.linalg.norm(point(w)+v*dt-point(z))
                if distance>gate:
                    continue
                appearance = appearance_cost(w,z)
                cost[i,j] = (distance/gate+.12*min(np.linalg.norm(v-u)/4,1)+.1*appearance
                             +.08*(2-w['confidence']-z['confidence'])+.05*abs(dt)*fps)
        for i,j,value,unclear in assign_unambiguous(cost,.23):
            key = wide[i]['chain'],zoom[j]['chain']
            if unclear:
                ambiguous.append(dict(frame=k,wide=key[0],zoom=key[1],cost=value,reason='close_alternative'))
            else:
                votes[key].append(value)
    joined,links,used = {},[],set()
    for (w,z), evidence in sorted(votes.items(),key=lambda p:(-len(p[1]),np.mean(p[1]))):
        support = len(evidence)
        ratio = support/opportunities[w,z]
        competitor = max((len(v) for (a,b),v in votes.items() if (a,b)!=(w,z) and (a==w or b==z)),default=0)
        confidence = float(ratio * max(0,1-np.mean(evidence)))
        accepted = (support>=4 and ratio>=.60 and confidence>=.10 and
                    competitor<.65*support and w not in used and z not in used)
        links.append(dict(wide=w,zoom=z,votes=support,opportunities=opportunities[w,z],
                          cost=float(np.mean(evidence)),accepted=int(accepted),match_confidence=confidence))
        if accepted:
            joined[z]=(w,confidence)
            used.update((w,z))
        else:
            ambiguous.append(dict(wide=w,zoom=z,reason='insufficient_or_conflicting_support'))
    # A camera handoff has no simultaneous observations. Require motion towards
    # the adjacent ownership area and reject ambiguous endpoint predictions.
    wide_chains = [k for k in temporal if k not in used and temporal[k][0]['camera']=='wide']
    zoom_chains = [k for k in temporal if k not in used and temporal[k][0]['camera']=='zoom']
    cost = np.full((len(wide_chains),len(zoom_chains)),1e6)
    for i,w in enumerate(wide_chains):
        for j,z in enumerate(zoom_chains):
            a,b = sorted((temporal[w],temporal[z]),key=lambda rs:rs[0]['t'])
            tail,head = a[-1],b[0]
            dt = head['t']-tail['t']
            if len(a)<5 or len(b)<5 or not .025<dt<=config['tracklet_gap_s']:
                continue
            d0,d1 = tail['roi_distance'],head['roi_distance']
            if max(abs(d0),abs(d1))>config['buffer_m']:
                continue
            trend = d1-d0 if tail['camera']=='wide' else d0-d1
            if trend<=.1:
                continue
            v,u = velocity(a,True),velocity(b,False)
            distance = np.linalg.norm(point(tail)+v*dt-point(head))
            if distance<.65 and max(np.linalg.norm(v),np.linalg.norm(u))<9 and np.linalg.norm(v-u)<3:
                cost[i,j] = distance/.65+.15*np.linalg.norm(v-u)/3+.1*appearance_cost(tail,head)
    for i,j,value,unclear in assign_unambiguous(cost,.30):
        w,z = wide_chains[i],zoom_chains[j]
        accepted = not unclear and value < .65
        confidence = .5 * max(0,1-value)
        links.append(dict(wide=w,zoom=z,votes=0,opportunities=0,cost=value,
                          accepted=int(accepted),match_confidence=confidence,method='handoff'))
        if accepted:
            joined[z]=(w,confidence)
        else:
            ambiguous.append(dict(wide=w,zoom=z,cost=value,reason='uncertain_handoff'))
    roots = sorted({joined.get(k,(k,0))[0] for k in chain.values()})
    ids = {k:i+1 for i,k in enumerate(roots)}
    mapping = {k:ids[joined.get(v,(v,0))[0]] for k,v in chain.items()}
    duplicates,output = [],[]
    buffer_m = config['buffer_m']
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
            selected = max(group,key=lambda r:(r['camera']=='zoom' and r['roi_distance']>buffer_m,
                                               r['confidence']/r['position_uncertainty']))
            other = [r for r in group if r is not selected]
            match = max(joined.get(r['chain'],('',0))[1] for r in group)
            position = uncertainty = None
            if other:
                alternative = other[0]
                distance = float(np.linalg.norm(point(selected)-point(alternative)))
                duplicates.append(dict(frame=k,global_id=gid,selected=selected['key'],
                                       alternative=alternative['key'],distance_m=distance))
                if all(abs(r['roi_distance'])<=buffer_m for r in group) and distance<=gate:
                    weights = [max(.05,r['confidence'])/r['position_uncertainty']**2 for r in group]
                    position = np.average([point(r) for r in group],axis=0,weights=weights)
                    uncertainty = max(min(r['position_uncertainty'] for r in group),
                                      distance/2)
            output.append(export_row(selected,k,start+k/fps,gid,match,position,uncertainty))
    return output,n,mapping,links,stitched,ambiguous,duplicates
