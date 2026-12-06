"""Shared metric field geometry. Left and right mean low and high world Y."""
import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMPROVED = ROOT / 'output/improved'


def dimensions():
    cfg = json.loads((ROOT / 'config/field_dimensions.json').read_text())
    L, W = cfg['length_m'], cfg['width_m']
    values = [L, W, *(cfg[k] for k in (
        'goal_depth', 'goal_width', 'penalty_depth', 'penalty_width',
        'center_circle_radius', 'penalty_mark_distance'))]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError('Field dimensions must be finite and positive')
    if max(cfg['goal_width'], cfg['penalty_width'], 2 * cfg['center_circle_radius']) > W:
        raise ValueError('Field markings exceed field width')
    return cfg


def field_regions(cfg):
    length, width = cfg['length_m'], cfg['width_m']
    regions = {'soccer': [[0, 0], [length, 0], [length, width], [0, width]]}
    track = cfg.get('running_track')
    if track:
        for key in ('outer', 'inner'):
            polygon = np.asarray(track[key + '_m'], dtype=np.float32)
            if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
                    or not np.isfinite(polygon).all() or cv2.contourArea(polygon) < 1):
                raise ValueError(f'Invalid running track {key} boundary in metres')
            regions['track_' + key] = track[key + '_m']
    court = cfg.get('basketball_court')
    if court:
        (x0, y0), (x1, y1) = court['min_m'], court['max_m']
        if not (np.isfinite([x0, y0, x1, y1]).all() and x0 < x1 and y0 < y1):
            raise ValueError('Invalid basketball court bounds in metres')
        regions['basketball'] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return regions


def track_lane_lines(track):
    """Interpolated lane separators between the inner and outer track boundaries."""
    inner = np.asarray(track['inner_m'], dtype=np.float64)
    outer = np.asarray(track['outer_m'], dtype=np.float64)
    lanes = int(track.get('lanes', 8))
    if inner.shape != outer.shape or lanes < 2:
        return
    for k in range(1, lanes):
        line = inner + (outer - inner) * k / lanes
        yield np.vstack((line, line[:1]))


def basketball_markings(court):
    """Court outline and markings. Baselines are at the low and high world Y ends."""
    (x0, y0), (x1, y1) = court['min_m'], court['max_m']
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = court.get('circle_radius', 1.8)
    yield [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    yield [(x0, cy), (x1, cy)]
    circle = np.linspace(0, 2 * np.pi, 49)
    yield np.c_[cx + r * np.cos(circle), cy + r * np.sin(circle)]
    half_key = court.get('key_width', 4.9) / 2
    depth = court.get('key_depth', 5.8)
    arc_radius = court.get('three_point_radius', 6.75)
    side = (x1 - x0) / 2 - court.get('three_point_side_margin', .9)
    for base, d in ((y0, 1), (y1, -1)):
        front = base + d * depth
        yield [(cx - half_key, base), (cx - half_key, front), (cx + half_key, front), (cx + half_key, base)]
        half = np.linspace(0, np.pi, 25)
        yield np.c_[cx + r * np.cos(half), front + d * r * np.sin(half)]
        basket = base + d * court.get('basket_distance', 1.575)
        side = min(side, arc_radius)
        reach = np.sqrt(max(arc_radius ** 2 - side ** 2, 0))
        start = np.arctan2(reach, side)
        angles = np.linspace(start, np.pi - start, 41)
        arc = np.c_[cx + arc_radius * np.cos(angles), basket + d * arc_radius * np.sin(angles)]
        yield np.vstack(([(cx + side, base)], arc, [(cx - side, base)]))
        yield [(cx, basket)]


ZONES = ('soccer', 'basketball', 'track', 'other')


def zone_of(xy, zones):
    """Name of the area containing a world point; ``zones`` holds float32 polygons."""
    point = (float(xy[0]), float(xy[1]))
    for name in ('basketball', 'soccer'):
        if name in zones and cv2.pointPolygonTest(zones[name], point, False) >= 0:
            return name
    if 'track_outer' in zones and cv2.pointPolygonTest(zones['track_outer'], point, False) >= 0:
        if 'track_inner' not in zones or cv2.pointPolygonTest(zones['track_inner'], point, False) < 0:
            return 'track'
    return 'other'


def analysis_boundary(cal):
    regions = cal.get('regions', {})
    if 'track_outer' in regions:
        return np.asarray(regions['track_outer'], np.float32)
    if 'soccer' in regions:
        return np.asarray(regions['soccer'], np.float32)
    length, width = cal['soccer_dimensions_m']
    return np.asarray([[0, 0], [length, 0], [length, width], [0, width]], np.float32)


def limit_filtered_positions(rows, cal):
    """Keep smoothed tracks inside the site, using an observed footpoint at the edge."""
    if 'track_outer' not in cal.get('regions', {}):
        return rows
    boundary = analysis_boundary(cal)
    bounded = []
    for row in rows:
        if cv2.pointPolygonTest(boundary, (row['x_m'], row['y_m']), False) < 0:
            if row['x_raw'] == '' or cv2.pointPolygonTest(boundary, (row['x_raw'], row['y_raw']), False) < 0:
                continue
            row = dict(row, x_m=row['x_raw'], y_m=row['y_raw'])
        bounded.append(row)
    return bounded


def markings(cfg):
    L, W = cfg['length_m'], cfg['width_m']
    yield [(0, 0), (0, W), (L, W), (L, 0), (0, 0)]
    yield [(L / 2, 0), (L / 2, W)]
    angles = np.linspace(0, 2 * np.pi, 73)
    yield np.c_[np.cos(angles), np.sin(angles)] * cfg['center_circle_radius'] + [L / 2, W / 2]
    for x, direction in [(0, 1), (L, -1)]:
        for box in ('goal', 'penalty'):
            y0, y1 = (W - cfg[f'{box}_width']) / 2, (W + cfg[f'{box}_width']) / 2
            front = x + direction * cfg[f'{box}_depth']
            yield [(x, y0), (front, y0), (front, y1), (x, y1)]
        yield [(x + direction * cfg['penalty_mark_distance'], W / 2)]
