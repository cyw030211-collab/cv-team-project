"""Estimate directional group movement from measured field-map crossings."""

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from field_geometry import IMPROVED, dimensions
from field_map import pixel
from group_regions import RegionTracker, segment_regions
from world_homography import load_json
from zone_panel import ZonePanel, attach, count_zones, load_zones, people_in


@dataclass(frozen=True)
class Sample:
    frame: int
    time: float
    xy: tuple
    segment: str


@dataclass
class Crossing:
    crossing_id: int
    time_s: float
    camera: str
    local_id: str
    global_id: str
    from_x: int
    from_y: int
    to_x: int
    to_y: int
    axis: str
    line: int
    edge: int
    direction: str
    x_m: float
    y_m: float


@dataclass
class Group:
    group_id: int
    start_s: float
    end_s: float
    axis: str
    line: int
    first_edge: int
    last_edge: int
    direction: str
    positive_crossings: int
    negative_crossings: int
    local_track_count: int
    global_id_count: int
    crossing_ids: str


def read_tracks(path, boundary):
    tracks = defaultdict(list)
    required = {'frame_id','timestamp','tracking_status','x_raw_m','y_raw_m',
                'camera_id','local_id','global_id'}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path} is missing columns: {", ".join(sorted(missing))}')
        for r in reader:
            if r['tracking_status'] != 'measured' or r.get('observed') == '0':
                continue
            key = (r['camera_id'], r['local_id'], r['global_id'])
            if not all(key):
                continue
            xy = (float(r['x_raw_m']), float(r['y_raw_m']))
            time = float(r['timestamp'])
            if (math.isfinite(time) and all(map(math.isfinite, xy))
                    and cv2.pointPolygonTest(boundary, xy, False) >= 0):
                tracks[key].append(Sample(int(r['frame_id']), time, xy, r.get('segment','')))
    return tracks


def split_tracks(tracks, area):
    """Partition samples into those inside ``area`` and those outside it.

    A track that enters and leaves the area is cut at the frames where it does.
    The frame gap then stops crossings and motion estimates across the cut.
    """
    inside, outside = defaultdict(list), defaultdict(list)
    for key, samples in tracks.items():
        for s in samples:
            target = inside if cv2.pointPolygonTest(area, s.xy, False) >= 0 else outside
            target[key].append(s)
    return inside, outside


def track_area(saved):
    """Return the inner running-track polygon, or None when the map has no track."""
    if 'track_inner_m' in saved:
        polygon = saved['track_inner_m']
    elif 'boundary_m' in saved:
        # Maps generated before track_inner_m was saved use the same config file.
        polygon = dimensions().get('running_track', {}).get('inner_m')
    else:
        polygon = None
    if polygon is None:
        return None
    polygon = np.asarray(polygon, np.float32)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or cv2.contourArea(polygon) < 1:
        raise ValueError('Invalid inner running track boundary')
    return polygon


def axis_crossings(samples, key, axis, cells, widths, margin, origin):
    """Confirm only after reaching the far side of the boundary's dead band."""
    other = 1 - axis
    previous = stable_cell = pending = None
    for s in samples:
        cell = min(int((s.xy[axis]-origin[axis]) / widths[axis]), cells[axis]-1)
        if (previous is None or s.frame != previous.frame+1 or s.time <= previous.time
                or previous.segment != s.segment):
            stable_cell = pending = None
        else:
            old = min(int((previous.xy[axis]-origin[axis]) / widths[axis]), cells[axis]-1)
            if abs(cell-old) > 1:
                stable_cell = pending = None
            elif old != cell:
                line = max(old, cell)
                at = origin[axis] + line * widths[axis]
                fraction = (at-previous.xy[axis]) / (s.xy[axis]-previous.xy[axis])
                transverse = previous.xy[other]+fraction*(s.xy[other]-previous.xy[other])
                edge = min(int((transverse-origin[other]) / widths[other]), cells[other]-1)
                xy = (at,transverse) if axis==0 else (transverse,at)
                src = (old,edge) if axis==0 else (edge,old)
                dest = (cell,edge) if axis==0 else (edge,cell)
                name = 'xy'[axis]
                pending = Crossing(0, previous.time+fraction*(s.time-previous.time),
                                   *key, *src, *dest, name, line, edge,
                                   name+('+' if cell>old else '-'), *xy)
        # Only internal grid lines need a margin. The touchline is a field limit.
        left = s.xy[axis]-origin[axis]-cell*widths[axis]
        if ((cell==0 or left>=margin)
                and (cell==cells[axis]-1 or widths[axis]-left>=margin)):
            if pending and stable_cell is not None and abs(cell-stable_cell)==1:
                yield pending
            stable_cell, pending = cell, None
        previous = s


def detect_crossings(tracks, cells, widths, margin, origin=(0.,0.)):
    events = []
    for key, samples in tracks.items():
        samples.sort(key=lambda sample: sample.frame)
        for axis in (0,1):
            events.extend(axis_crossings(samples, key, axis, cells, widths, margin, origin))
    events.sort(key=lambda e: (e.time_s,e.camera,e.local_id,e.axis))
    for number,e in enumerate(events,1):
        e.crossing_id = number
    return events


def group_crossings(events, window):
    """Use bounded time windows and at most two adjacent segments of one line."""
    lines = defaultdict(list)
    for e in events:
        lines[e.axis,e.line].append(e)
    groups = []
    for line_events in lines.values():
        used = set()
        for i, seed in enumerate(line_events):
            if seed.crossing_id in used:
                continue
            nearby = []
            for j in range(i,len(line_events)):
                e = line_events[j]
                if e.time_s-seed.time_s > window:
                    break
                if abs(e.edge-seed.edge)<=1:
                    nearby.append(e)
            # Choose the better-supported side if both neighboring segments qualify.
            best, score = [], (0,0)
            for low in (seed.edge-1, seed.edge):
                batch = [e for e in nearby if low<=e.edge<=low+1 and e.direction==seed.direction
                         and e.crossing_id not in used]
                locals_count = len({(e.camera,e.local_id) for e in batch})
                gids_count = len({e.global_id for e in batch})
                strength = (min(locals_count,gids_count), len(batch))
                if strength[0]>=2 and strength>score:
                    best, score = batch, strength
            if not best:
                continue
            used.update(e.crossing_id for e in best)
            first, last = min(e.edge for e in best), max(e.edge for e in best)
            # Counts describe all traffic on these edges during the candidate.
            # crossing_ids lists only the events supporting this direction.
            traffic = [e for e in line_events if seed.time_s<=e.time_s<=best[-1].time_s
                       and first<=e.edge<=last]
            positive = sum(e.direction.endswith('+') for e in traffic)
            groups.append(Group(0,seed.time_s,best[-1].time_s,seed.axis,seed.line,first,last,
                                seed.direction,positive,len(traffic)-positive,
                                len({(e.camera,e.local_id) for e in best}),
                                len({e.global_id for e in best}),
                                ' '.join(str(e.crossing_id) for e in best)))
    groups.sort(key=lambda g: (g.start_s,g.axis,g.line))
    for number,g in enumerate(groups,1):
        g.group_id = number
    return groups


def write_table(path, row_type, rows):
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        with temp.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=[f.name for f in fields(row_type)])
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def heatmap_observations(tracks, events, groups, fps):
    """Collect one measured position per person/frame and short, continuous motion."""
    by_id = {event.crossing_id:event for event in events}
    intervals = defaultdict(list)
    for group in groups:
        total = group.positive_crossings + group.negative_crossings
        aligned = group.positive_crossings if group.direction.endswith('+') else group.negative_crossings
        members = set()
        for number in group.crossing_ids.split():
            e = by_id[int(number)]
            members.add((e.camera,e.local_id,e.global_id))
        for key in members:
            intervals[key].append((group.start_s,group.end_s,aligned/total))

    frames = defaultdict(dict)
    lag = max(1,round(.4*fps))
    for key,samples in tracks.items():
        run_start = 0
        for i,s in enumerate(samples):
            if i and (s.frame!=samples[i-1].frame+1 or s.segment!=samples[i-1].segment):
                run_start = i
            direction = (0.,0.)
            if i-run_start>=lag:
                old = samples[i-lag]
                dt = s.time-old.time
                dx,dy = s.xy[0]-old.xy[0],s.xy[1]-old.xy[1]
                distance = math.hypot(dx,dy)
                if dt>0 and .7*dt<=distance<=10*dt:
                    direction = (dx/distance,dy/distance)
            flow = max((weight for a,b,weight in intervals[key] if a<=s.time<=b),default=0.)
            frames[s.frame][key[2]] = (s.xy,direction,flow)
    return frames


def evidence_surface(observations, config, gx, gy, cell_m):
    """Continuous spatial support on a metric sampling grid, in map orientation."""
    if not observations:
        return np.zeros((len(gy),len(gx)),np.float32)
    positions, directions, crossings = zip(*observations.values())
    positions = np.asarray(positions,dtype=np.float32)
    directions = np.asarray(directions,dtype=np.float32)
    delta = positions[:,None,:]-positions[None,:,:]
    neighbors = np.exp(-np.sum(delta**2,axis=2)/(2*(1.2*cell_m)**2))
    np.fill_diagonal(neighbors,0)
    # Each distinct neighbor contributes by proximity; aligned motion adds evidence.
    proximity = -np.expm1(-neighbors.sum(axis=1))
    agreement = np.maximum(directions @ directions.T,0)
    moving = -np.expm1(-(neighbors*agreement).sum(axis=1))
    weights = (.08+.50*proximity+.30*moving+.40*np.asarray(crossings)).astype(np.float32)

    # Spread evidence at two scales so nearby groups blend smoothly into the
    # surrounding field. Both kernels use metres, irrespective of map rotation.
    centers = np.asarray([pixel(pos,config) for pos in positions],dtype=np.float32)
    dx2 = ((gx[:,None]-centers[:,0])/config['ppm'])**2
    dy2 = ((gy[:,None]-centers[:,1])/config['ppm'])**2
    surface = np.zeros((len(gy),len(gx)),np.float32)
    for width,share in ((cell_m,.70),(2.6*cell_m,.30)):
        x = np.exp(-dx2/(2*width**2))
        y = np.exp(-dy2/(2*width**2))
        surface += share*((y*weights) @ x.T)
    # Use the same scale for all frames, including frames with sparse evidence.
    return -np.expm1(-.75*surface)


def region_heatmap(surface, observations, config, gx, gy, tracker, frame):
    # Compute region geometry and motion in the same axes as the evidence field.
    step = np.array([gy[1]-gy[0],gx[1]-gx[0]])
    origin = np.array([gy[0],gx[0]])
    points, directions = [], []
    for pos, direction, _ in observations.values():
        p = np.array(pixel(pos,config)[::-1])
        index = np.rint((p-origin)/step).astype(int)
        points.append(np.clip(index,0,np.array(surface.shape)-1))
        tip = pixel(np.add(pos,direction),config)[::-1]
        directions.append((tip-p)/config['ppm'])
    labels, regions = segment_regions(surface,step/config['ppm'],tracker.cell_m,
                                      np.asarray(points),np.asarray(directions))
    colors = tracker.update(frame,regions)
    # Unresolved evidence retains its intensity in gray. Blend the basin colors
    # on the metric grid before enlargement so watershed borders stay soft.
    inks = np.full((len(regions)+1,3),115,dtype=np.float32)
    for label, (_,color) in colors.items():
        inks[label] = color
    tint = cv2.GaussianBlur(inks[labels],(0,0),max(.5,tracker.cell_m*.4))
    base = np.array([238,242,246],dtype=np.float32)
    heat = base + (tint-base)*surface[:,:,None]
    return np.rint(heat).astype(np.uint8),sorted(colors.values())


def track_object_frames(tracks):
    """Map frame -> [(global_id, xy)] for people shown individually on the track."""
    frames = defaultdict(list)
    for key, samples in tracks.items():
        for s in samples:
            frames[s.frame].append((key, s.xy))
    return frames


def draw_track_objects(image, frame, current, trails, config, fps, font):
    """Draw recent movement as a fading trail and the current position as a dot."""
    keep = max(2, round(1.5*fps))
    for key, xy in current:
        trail = trails.setdefault(key, [])
        if trail and frame-trail[-1][0] > max(1, round(.3*fps)):
            trail.clear()  # A long gap means the person was lost; do not join the gap.
        trail.append((frame, pixel(xy, config)))
    for key in list(trails):
        trail = [point for point in trails[key] if frame-point[0] < keep]
        if not trail:
            del trails[key]
            continue
        trails[key] = trail
        for (f0, a), (_, b) in zip(trail, trail[1:]):
            age = (frame-f0)/keep
            shade = int(40+150*age)
            cv2.line(image, a, b, (shade, shade, shade), 2, cv2.LINE_AA)
        if trail[-1][0] == frame:
            center = trail[-1][1]
            cv2.circle(image, center, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(image, center, 5, (35, 35, 35), 1, cv2.LINE_AA)
            cv2.putText(image, str(key[2]), (center[0]+7, center[1]-6), font, .38,
                        (35, 35, 35), 1, cv2.LINE_AA)


def zone_frames(path):
    """Frame -> [(xy, people, global_id)] for every marker the final map shows.

    Uses the final (smoothed, gap-filled) positions, so the markers match final_map.mp4.
    """
    frames = defaultdict(list)
    with path.open(newline='', encoding='utf-8-sig') as stream:
        for r in csv.DictReader(stream):
            if r.get('status', r['tracking_status']) == 'occluded_overlap' or not r.get('x_m'):
                continue
            frames[int(r['frame_id'])].append(((float(r['x_m']), float(r['y_m'])), people_in(r),
                                               r['global_id']))
    return frames


def render_video(map_dir, destination, boundary, widths, tracks, events, groups,
                 cluster_area=None, track_tracks=None, tracks_csv=None):
    config = load_json(map_dir/'field_map_config.json')
    clock = load_json(map_dir/'global_id_mapping.json')
    start,fps = clock['start_s'],clock['fps']
    count = math.floor((clock['end_s']-start)*fps+1e-8)+1
    if count<=0 or fps<=0:
        raise ValueError('Invalid map timeline')
    field = cv2.imdecode(np.frombuffer((map_dir/'field_map.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    if field is None or field.shape[:2]!=(config['height'],config['width']):
        raise ValueError('Field image and map geometry do not match')
    a,b = pixel(boundary.min(axis=0),config),pixel(boundary.max(axis=0),config)
    x0,x1 = sorted((a[0],b[0]))
    y0,y1 = sorted((a[1],b[1]))
    if not (0<=x0<x1<field.shape[1] and 0<=y0<y1<field.shape[0]):
        raise ValueError('Pitch bounds are outside the field map image')
    # Sample at approximately 1 m; interpolate to the full video resolution.
    gx = np.linspace(x0,x1,1+math.ceil((x1-x0)/config['ppm']),dtype=np.float32)
    gy = np.linspace(y0,y1,1+math.ceil((y1-y0)/config['ppm']),dtype=np.float32)
    # Group evidence is painted only where groups are estimated (inside the track).
    area = boundary if cluster_area is None else cluster_area
    pixels = np.array([pixel(p,config) for p in area],np.int32) - [x0,y0]
    mask = np.zeros((y1-y0+1,x1-x0+1),np.uint8)
    cv2.fillPoly(mask,[pixels.astype(np.int32)],1)
    inside = mask.astype(bool)
    sampled = inside[np.ix_(np.rint(gy-y0).astype(int),np.rint(gx-x0).astype(int))]
    frames = heatmap_observations(tracks,events,groups,fps)
    tracker = RegionTracker(fps,min(widths))
    present = zone_frames(tracks_csv) if tracks_csv is not None else {}
    if track_tracks and present and cluster_area is not None:
        # Draw track users from the final positions, including interpolated frames,
        # so a missed detection does not make the marker vanish for a frame.
        runners = defaultdict(list)
        for frame, markers in present.items():
            for xy, _, gid in markers:
                if (cv2.pointPolygonTest(cluster_area, xy, False) < 0
                        and cv2.pointPolygonTest(boundary, xy, False) >= 0):
                    runners[frame].append((('', '', gid), xy))
    else:
        runners = track_object_frames(track_tracks or {})
    trails = {}
    markings = np.min(field[y0:y1+1,x0:x1+1],axis=2)>225
    footer = np.full((34,field.shape[1],3),237,np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(footer,(12,11),(24,23),(115,115,115),-1)
    cv2.putText(footer,'Unassigned',(31,23),font,.45,(60,60,60),1,cv2.LINE_AA)
    legend_x = 135
    if track_tracks:
        cv2.circle(footer,(legend_x+6,17),5,(255,255,255),-1,cv2.LINE_AA)
        cv2.circle(footer,(legend_x+6,17),5,(35,35,35),1,cv2.LINE_AA)
        cv2.putText(footer,'Track person',(legend_x+18,23),font,.45,(60,60,60),1,cv2.LINE_AA)
        legend_x += 125
    background = np.vstack((field,footer))
    height,width = background.shape[:2]
    panel = ZonePanel(height) if tracks_csv is not None else None
    if panel:
        zones = load_zones(config)
    video_size = (width+(panel.width if panel else 0),height)
    temp = destination.with_name(f'.grid-flow-{uuid4().hex}.mp4')
    writer = cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),fps,video_size)
    previous = None
    decay = math.exp(-1/(.3*fps))
    try:
        if not writer.isOpened():
            raise RuntimeError(f'Cannot write {destination}')
        for frame in range(count):
            observations = frames.get(frame,{})
            surface = evidence_surface(observations,config,gx,gy,min(widths))
            surface[~sampled] = 0
            if previous is not None:
                surface = decay*previous+(1-decay)*surface
            previous = surface
            small, legend = region_heatmap(surface,observations,config,gx,gy,tracker,frame)
            heat = cv2.resize(small,(x1-x0+1,y1-y0+1),interpolation=cv2.INTER_LINEAR)
            heat[markings] = .22*heat[markings]+.78*np.array([255,255,255])
            image = background.copy()
            cv2.copyTo(heat, mask, image[y0:y1+1,x0:x1+1])
            draw_track_objects(image,frame,runners.get(frame,()),trails,config,fps,font)
            x = legend_x
            for gid,color in legend:
                label = f'G{gid}'
                length = cv2.getTextSize(label,font,.45,1)[0][0]
                if x+length+20>=width-86:
                    break
                cv2.rectangle(image,(x,height-23),(x+12,height-11),color,-1)
                cv2.putText(image,label,(x+18,height-11),font,.45,(60,60,60),1,cv2.LINE_AA)
                x += length+31
            cv2.putText(image,f'{start+frame/fps:.2f} s',(width-86,height-12),font,.48,
                        (60,60,60),1,cv2.LINE_AA)
            if panel:
                shown = [(xy, people) for xy, people, _ in present.get(frame,())]
                image = attach(image,panel.render(count_zones(shown,zones)))
            writer.write(image)
        writer.release()
        temp.replace(destination)
    finally:
        writer.release()
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=IMPROVED/'map/final_tracks.csv')
    parser.add_argument('--output-dir',type=Path,default=IMPROVED/'grid_flow')
    parser.add_argument('--cols',type=int,help='Cells along world X (default: about 5 m per cell)')
    parser.add_argument('--rows',type=int,help='Cells along world Y (default: about 5 m per cell)')
    parser.add_argument('--margin-m',type=float,default=.6)
    parser.add_argument('--window-s',type=float,default=2.)
    parser.add_argument('--video',action=argparse.BooleanOptionalAction,default=True,
                        help='Save the continuous full-field group heatmap (default: enabled)')
    parser.add_argument('--track-as-objects',action=argparse.BooleanOptionalAction,default=True,
                        help='Exclude the running track from group estimation and draw people '
                             'there as individual moving dots (default: enabled)')
    args = parser.parse_args()
    map_path = args.input.parent/'field_map_config.json'
    saved = load_json(map_path) if map_path.is_file() else {}
    if 'boundary_m' in saved:
        boundary = np.asarray(saved['boundary_m'], np.float32)
    else:
        # Older maps and standalone CSVs used the soccer pitch as their analysis area.
        field = dimensions()
        length,width = field['length_m'],field['width_m']
        boundary = np.float32([[0,0],[length,0],[length,width],[0,width]])
    origin = tuple(map(float,boundary.min(axis=0)))
    size = np.ptp(boundary, axis=0).astype(float)
    cells = tuple(math.ceil(span/5) if n is None else n for span,n in zip(size,(args.cols,args.rows)))
    if min(cells)<1 or not math.isfinite(args.window_s) or args.window_s<=0:
        parser.error('Grid dimensions and time window must be positive')
    widths = tuple(length/n for length,n in zip(size,cells))
    if not 0<=args.margin_m<min(widths)/2:
        parser.error('Margin must be nonnegative and smaller than half the cell size')
    tracks = read_tracks(args.input,boundary)
    inner = track_area(saved) if args.track_as_objects else None
    if inner is None:
        track_tracks = {}
    else:
        # Group estimation covers the pitch side of the track; track users are drawn individually.
        tracks, track_tracks = split_tracks(tracks,inner)
    events = detect_crossings(tracks,cells,widths,args.margin_m,origin)
    groups = group_crossings(events,args.window_s)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    write_table(args.output_dir/'crossings.csv',Crossing,events)
    write_table(args.output_dir/'group_flow.csv',Group,groups)
    if args.video:
        render_video(args.input.parent,args.output_dir/'grid_flow.mp4',boundary,widths,tracks,
                     events,groups,inner,track_tracks,args.input)
    print(f'{len(events)} crossings, {len(groups)} group candidates, '
          f'{len(track_tracks)} track-only tracks -> {args.output_dir}')


if __name__=='__main__':
    main()
