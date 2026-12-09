"""Trajectory-based activity recognition combined with field zones.

Labels every fused map track row with a motion state (stationary / walking /
running) from a sliding window of speeds and positions, then combines it with
the area the person is in (track, soccer, basketball, other). No video is
decoded; only the existing tracks are used.

map_main.py calls annotate() automatically, so a normal map run already
writes everything below into its map folder (default output/map):
  final_tracks.csv             + zone, motion, activity, confidence, window features
  final_map.mp4                coloured by activity, with a current-activity panel
  activity_segments.csv        contiguous activity intervals per person
  zone_activity_summary.csv    zone x activity person-seconds, mean/peak people
  activity_timeline.png        per-person activity timeline
  zone_activity_timeline.png   people per activity over time, one panel per zone
  zone_activity_heatmap.png    zone x activity person-seconds

Running this script directly re-labels an existing map folder in place (after
changing the thresholds in config/map_settings.json, for example).
"""
import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from field_geometry import OUTPUT, ROOT, ZONES, zone_of
from zone_panel import KOREAN as ZONE_KO, _font, load_zones

MOTIONS = ('stationary', 'walking', 'running')
# Four activity classes; 'unknown' only marks rows whose track is too short to judge.
ACTIVITIES = ('individual_running', 'group_ball', 'resting', 'walking', 'unknown')
ACTIVITY_KO = {'individual_running': '개인 달리기', 'group_ball': '집단 구기 활동', 'resting': '휴식·대기',
               'walking': '도보자', 'unknown': '판단 불가'}
# OpenCV cannot draw Hangul, so the map labels use short English names.
ACTIVITY_SHORT = {'individual_running': 'run', 'group_ball': 'ball game', 'resting': 'rest',
                  'walking': 'walk', 'unknown': '?'}
# Categorical slots 1-4 of the reference palette in fixed order; unknown is neutral gray.
ACTIVITY_HEX = {'individual_running': '#257de0', 'group_ball': '#f47230', 'resting': '#00b894',
                'walking': '#f2a600', 'unknown': '#9a9a9a'}
BALL_ZONES = ('soccer', 'basketball')
DEFAULTS = dict(window_s=1.5, min_window_s=.5, gap_s=.5, stop_enter_mps=.45, stop_exit_mps=.7,
                run_enter_mps=2.3, run_exit_mps=1.9, play_turn_dps=45., play_peak_mps=2.5,
                group_radius_m=20., group_min_others=2, min_duration_s=.6, zone_window_s=1.)
EXTRA_FIELDS = ['zone', 'motion', 'activity', 'activity_label', 'activity_confidence',
                'win_speed_mps', 'win_peak_speed_mps', 'straightness', 'turn_rate_dps', 'nearby_people']


def bgr(hex_color):
    value = hex_color.lstrip('#')
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def load_settings():
    path = ROOT / 'config/map_settings.json'
    cfg = dict(DEFAULTS)
    if path.is_file():
        cfg.update(json.loads(path.read_text(encoding='utf-8')).get('activity', {}))
    values = [float(v) for v in cfg.values()]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError('Activity settings must be finite and positive')
    if not cfg['stop_enter_mps'] < cfg['stop_exit_mps'] < cfg['run_exit_mps'] < cfg['run_enter_mps']:
        raise ValueError('Need stop_enter < stop_exit < run_exit < run_enter')
    return cfg


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames)


def write_csv(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- features

def window_features(t, x, y, speed, vx, vy, cfg):
    """Centred sliding-window statistics for one contiguous run of a person."""
    half = cfg['window_s'] / 2
    lo = np.searchsorted(t, t - half, 'left')
    hi = np.searchsorted(t, t + half, 'right')
    n = len(t)
    med, peak, straight, turn = (np.full(n, np.nan) for _ in range(4))
    ok = np.zeros(n, bool)
    heading_ok = np.hypot(vx, vy) > .8  # headings of slow people are noise
    heading = np.arctan2(vy, vx)
    for i in range(n):
        a, b = lo[i], hi[i]
        span = t[b - 1] - t[a]
        if span < cfg['min_window_s']:
            continue
        steps = np.hypot(np.diff(x[a:b]), np.diff(y[a:b]))
        path = steps.sum()
        s = speed[a:b]
        s = s[np.isfinite(s)]
        if len(s) == 0:
            s = steps / np.maximum(np.diff(t[a:b]), 1e-6)
        ok[i] = True
        med[i], peak[i] = np.median(s), np.percentile(s, 90)
        if path > .3:
            straight[i] = np.hypot(x[b - 1] - x[a], y[b - 1] - y[a]) / path
        h = heading[a:b][heading_ok[a:b]]
        turn[i] = np.degrees(np.abs(np.diff(np.unwrap(h))).sum()) / span if len(h) >= 3 else 0.
    return med, peak, straight, turn, ok


def hysteresis(med, ok, cfg):
    """Motion state with separate enter/exit thresholds so it does not flicker."""
    out, state = [], None
    for s, valid in zip(med, ok):
        if not valid or not np.isfinite(s):
            out.append('unknown')
            continue
        if state is None:
            state = ('stationary' if s < (cfg['stop_enter_mps'] + cfg['stop_exit_mps']) / 2 else
                     'running' if s > (cfg['run_exit_mps'] + cfg['run_enter_mps']) / 2 else 'walking')
        elif state == 'stationary':
            state = ('running' if s > cfg['run_enter_mps'] else
                     'walking' if s > cfg['stop_exit_mps'] else state)
        elif state == 'walking':
            state = ('stationary' if s < cfg['stop_enter_mps'] else
                     'running' if s > cfg['run_enter_mps'] else state)
        else:
            state = ('stationary' if s < cfg['stop_enter_mps'] else
                     'walking' if s < cfg['run_exit_mps'] else state)
        out.append(state)
    return out


def runs_of(labels):
    runs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((start, i, labels[start]))
            start = i
    return runs


def smooth_labels(labels, t, min_s):
    """Merge runs shorter than ``min_s`` into the longer neighbour (known labels first)."""
    labels = list(labels)
    if len(labels) < 2:
        return labels
    dt = float(np.median(np.diff(t)))
    duration = lambda run: t[run[1] - 1] - t[run[0]] + dt
    while True:
        runs = runs_of(labels)
        if len(runs) <= 1:
            return labels
        k = min(range(len(runs)), key=lambda j: duration(runs[j]))
        if duration(runs[k]) >= min_s:
            return labels
        neighbours = [runs[j] for j in (k - 1, k + 1) if 0 <= j < len(runs)]
        pick = max(neighbours, key=lambda run: (run[2] != 'unknown', duration(run)))
        start, end, _ = runs[k]
        labels[start:end] = [pick[2]] * (end - start)


def mode_filter(labels, t, window_s):
    half = window_s / 2
    lo = np.searchsorted(t, t - half, 'left')
    hi = np.searchsorted(t, t + half, 'right')
    return [Counter(labels[a:b]).most_common(1)[0][0] for a, b in zip(lo, hi)]


def rolling_median(values, t, window_s):
    half = window_s / 2
    lo = np.searchsorted(t, t - half, 'left')
    hi = np.searchsorted(t, t + half, 'right')
    return np.array([np.median(values[a:b]) for a, b in zip(lo, hi)])


def nearby_counts(rows, cfg):
    """Per row: other people in the same ball court/field within group_radius_m, same frame."""
    frames = defaultdict(list)
    for r in rows:
        r['_nb'] = 0
        if r['zone'] in BALL_ZONES and r['status'] != 'rejected' and np.isfinite([r['_x'], r['_y']]).all():
            frames[r['_frame']].append(r)
    for group in frames.values():
        xy = np.array([[r['_x'], r['_y']] for r in group])
        zone = np.array([r['zone'] for r in group])
        close = (np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) <= cfg['group_radius_m']) & \
                (zone[:, None] == zone[None])
        for r, n in zip(group, close.sum(axis=1) - 1):
            r['_nb'] = int(n)


def activity_of(zone, motion, turn, peak, nearby, cfg):
    """individual_running / group_ball / resting / walking from motion, area and company."""
    if motion == 'unknown':
        return 'unknown'
    if motion == 'stationary':
        return 'resting'
    agile = (np.isfinite(turn) and turn >= cfg['play_turn_dps']) or \
            (np.isfinite(peak) and peak >= cfg['play_peak_mps'])
    if zone in BALL_ZONES and nearby >= cfg['group_min_others'] and (motion == 'running' or agile):
        return 'group_ball'
    return 'individual_running' if motion == 'running' else 'walking'


def confidence(speed, status, activity, cfg):
    if activity == 'unknown' or not np.isfinite(speed):
        return 0.
    bounds = np.array([cfg[k] for k in ('stop_enter_mps', 'stop_exit_mps', 'run_exit_mps', 'run_enter_mps')])
    value = .5 + .5 * min(1., np.abs(bounds - speed).min() / .4)
    if status == 'interpolated':
        value *= .7
    elif status == 'occluded_overlap':
        value *= .8
    return round(value, 3)


def classify(rows, zones, fps, cfg):
    """Add EXTRA_FIELDS to every row in place."""
    people = defaultdict(list)
    for r in rows:
        r['_frame'] = int(float(r['frame']))
        r['_t'] = num(r['timestamp'])
        r['_x'], r['_y'] = num(r['x_m']), num(r['y_m'])
        people[r['global_id']].append(r)
    gap = max(1, round(cfg['gap_s'] * fps))
    for r in rows:
        r.update(zone='', motion='unknown', activity='unknown', activity_label=ACTIVITY_KO['unknown'],
                 activity_confidence=0., win_speed_mps='', win_peak_speed_mps='', straightness='',
                 turn_rate_dps='', nearby_people='')
        if np.isfinite([r['_x'], r['_y']]).all():
            r['zone'] = zone_of((r['_x'], r['_y']), zones)
    nearby_counts(rows, cfg)
    for person in people.values():
        person.sort(key=lambda r: r['_frame'])
        valid = [r for r in person if r['status'] != 'rejected' and np.isfinite([r['_x'], r['_y'], r['_t']]).all()]
        # Split into runs at frame gaps and at segment changes.
        runs, current = [], []
        for r in valid:
            if current and (r['_frame'] - current[-1]['_frame'] > gap or r['segment'] != current[-1]['segment']):
                runs.append(current)
                current = []
            current.append(r)
        if current:
            runs.append(current)
        for run in runs:
            t = np.array([r['_t'] for r in run])
            x = np.array([r['_x'] for r in run])
            y = np.array([r['_y'] for r in run])
            speed = np.array([num(r['speed_mps']) for r in run])
            vx = np.nan_to_num(np.array([num(r['vx_mps']) for r in run]))
            vy = np.nan_to_num(np.array([num(r['vy_mps']) for r in run]))
            med, peak, straight, turn, ok = window_features(t, x, y, speed, vx, vy, cfg)
            motion = smooth_labels(hysteresis(med, ok, cfg), t, cfg['min_duration_s'])
            zone = smooth_labels(mode_filter([r['zone'] for r in run], t, cfg['zone_window_s']), t,
                                 cfg['min_duration_s'])
            nearby = rolling_median(np.array([r['_nb'] for r in run], float), t, cfg['window_s'])
            activity = [activity_of(z, m, tr, p, nb, cfg)
                        for z, m, tr, p, nb in zip(zone, motion, turn, peak, nearby)]
            activity = smooth_labels(activity, t, cfg['min_duration_s'])
            for i, r in enumerate(run):
                r.update(zone=zone[i], motion=motion[i], activity=activity[i],
                         activity_label=ACTIVITY_KO[activity[i]],
                         activity_confidence=confidence(med[i], r['status'], activity[i], cfg),
                         nearby_people=round(float(nearby[i]), 1))
                for key, value in (('win_speed_mps', med[i]), ('win_peak_speed_mps', peak[i]),
                                   ('straightness', straight[i]), ('turn_rate_dps', turn[i])):
                    r[key] = round(float(value), 3) if np.isfinite(value) else ''
    return people


# ---------------------------------------------------------------- summaries

def segments(people, fps, gap_s):
    out = []
    for gid, person in people.items():
        current = []
        for r in person + [None]:
            if current and (r is None or r['activity'] != current[-1]['activity']
                            or r['_frame'] - current[-1]['_frame'] > max(1, round(gap_s * fps))):
                speeds = [num(c['win_speed_mps']) for c in current]
                speeds = [s for s in speeds if np.isfinite(s)]
                zone = Counter(c['zone'] for c in current).most_common(1)[0][0]
                start, end = current[0]['_t'], current[-1]['_t'] + 1 / fps
                out.append(dict(global_id=int(gid), activity=current[0]['activity'],
                                activity_label=ACTIVITY_KO[current[0]['activity']], zone=zone,
                                start_s=round(start, 3), end_s=round(end, 3), duration_s=round(end - start, 3),
                                frames=len(current),
                                mean_speed_mps=round(float(np.mean(speeds)), 3) if speeds else ''))
                current = []
            if r is not None:
                current.append(r)
    return sorted(out, key=lambda s: (s['global_id'], s['start_s']))


def per_frame_counts(rows):
    counts = defaultdict(Counter)
    for r in rows:
        counts[r['_frame']][(r['zone'] or 'other', r['activity'])] += 1
    return counts


def zone_summary(rows, counts, n_frames, fps):
    out = []
    zone_total = Counter()
    for r in rows:
        zone_total[r['zone'] or 'other'] += 1
    ids = defaultdict(set)
    for r in rows:
        ids[(r['zone'] or 'other', r['activity'])].add(r['global_id'])
    for zone in ZONES + ('all',):
        for activity in ACTIVITIES:
            keys = [(z, activity) for z in ZONES] if zone == 'all' else [(zone, activity)]
            per_frame = [sum(c[k] for k in keys) for c in counts.values()]
            total = sum(per_frame)
            if total == 0:
                continue
            denominator = sum(zone_total.values()) if zone == 'all' else zone_total[zone]
            out.append(dict(zone=zone, zone_label=ZONE_KO.get(zone, '전체'), activity=activity,
                            activity_label=ACTIVITY_KO[activity],
                            person_seconds=round(total / fps, 2),
                            mean_people=round(total / n_frames, 2), peak_people=max(per_frame),
                            people=len(set().union(*(ids[k] for k in keys))),
                            share_of_zone_pct=round(100 * total / denominator, 1)))
    return out


# ---------------------------------------------------------------- charts

def setup_matplotlib():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Malgun Gothic', 'NanumGothic', 'AppleGothic', 'Noto Sans CJK KR'):
        if name in names:
            plt.rcParams['font.family'] = name
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': '#9a9a9a',
                         'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666',
                         'axes.titleweight': 'bold', 'figure.dpi': 110})
    return plt


def legend_handles(activities):
    from matplotlib.patches import Patch
    return [Patch(facecolor=ACTIVITY_HEX[a], edgecolor='none', label=ACTIVITY_KO[a]) for a in activities]


def plot_person_timeline(plt, segs, path, duration, min_track_s=2.):
    total = Counter()
    for s in segs:
        total[s['global_id']] += s['duration_s']
    dropped = sum(v < min_track_s for v in total.values())
    segs = [s for s in segs if total[s['global_id']] >= min_track_s]
    order = sorted({s['global_id'] for s in segs},
                   key=lambda g: min(s['start_s'] for s in segs if s['global_id'] == g))
    row = {g: i for i, g in enumerate(order)}
    fig, ax = plt.subplots(figsize=(13, max(4., .2 * len(order) + 2.)))
    for s in segs:
        ax.broken_barh([(s['start_s'], s['duration_s'])], (row[s['global_id']] - .38, .76),
                       facecolors=ACTIVITY_HEX[s['activity']], edgecolor='white', linewidth=.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f'ID {g:03d}' for g in order], fontsize=7)
    ax.set_ylim(len(order) - .4, -.6)
    ax.set_xlim(min(s['start_s'] for s in segs), duration)
    ax.set_xlabel('시간 (초)')
    ax.grid(axis='x', color='#e6e6e6', linewidth=.6)
    ax.set_axisbelow(True)
    present = [a for a in ACTIVITIES if any(s['activity'] == a for s in segs)]
    ax.legend(handles=legend_handles(present), loc='lower left', bbox_to_anchor=(0, 1.0),
              ncol=len(present), frameon=False, fontsize=9)
    note = f' (관측 {min_track_s:g}초 미만 ID {dropped}개 제외)' if dropped else ''
    ax.set_title('사람별 활동 타임라인' + note, loc='left', pad=28)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_zone_timeline(plt, counts, n_frames, fps, start, path):
    per_bin = max(1, round(fps))  # 1-second averages read better than 20 Hz steps
    bins = int(np.ceil(n_frames / per_bin))
    present = [a for a in ACTIVITIES if any(k[1] == a for c in counts.values() for k in c)]
    zones = [z for z in ZONES if any(k[0] == z for c in counts.values() for k in c)]
    fig, axes = plt.subplots(len(zones), 1, figsize=(13, 2.1 * len(zones) + 1.2), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[:, 0]
    times = start + (np.arange(bins) + .5) * per_bin / fps
    for ax, zone in zip(axes, zones):
        data = np.zeros((len(present), bins))
        for frame, c in counts.items():
            for j, activity in enumerate(present):
                data[j, frame // per_bin] += c[(zone, activity)]
        filled = np.bincount(np.minimum(np.arange(n_frames) // per_bin, bins - 1), minlength=bins)
        data /= np.maximum(filled, 1)
        ax.stackplot(times, data, colors=[ACTIVITY_HEX[a] for a in present], edgecolor='white', linewidth=.5)
        ax.set_title(f'{ZONE_KO[zone]}  (평균 {data.sum(axis=0).mean():.1f}명)', loc='left', fontsize=10)
        ax.grid(axis='y', color='#e6e6e6', linewidth=.6)
        ax.set_axisbelow(True)
        ax.set_ylabel('인원 (명)')
    axes[-1].set_xlabel('시간 (초, 1초 평균)')
    axes[-1].set_xlim(start, start + n_frames / fps)
    axes[0].legend(handles=legend_handles(present), loc='lower left', bbox_to_anchor=(0, 1.25),
                   ncol=len(present), frameon=False, fontsize=9)
    fig.suptitle('구역별 활동 인원 변화', x=.01, ha='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_heatmap(plt, summary, path):
    activities = [a for a in ACTIVITIES if any(s['activity'] == a and s['zone'] != 'all' for s in summary)]
    zones = [z for z in ZONES if any(s['zone'] == z for s in summary)]
    grid = np.zeros((len(zones), len(activities)))
    share = np.zeros_like(grid)
    for s in summary:
        if s['zone'] in zones and s['activity'] in activities:
            i, j = zones.index(s['zone']), activities.index(s['activity'])
            grid[i, j], share[i, j] = s['person_seconds'], s['share_of_zone_pct']
    fig, ax = plt.subplots(figsize=(1.6 * len(activities) + 2.5, 1. * len(zones) + 1.4))
    ax.imshow(grid, cmap='Blues', aspect='auto', vmin=0, vmax=max(grid.max(), 1))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if grid[i, j] >= .5:
                dark = grid[i, j] > .55 * grid.max()
                ax.text(j, i, f'{grid[i, j]:.0f}\n({share[i, j]:.0f}%)', ha='center', va='center', fontsize=9,
                        color='white' if dark else '#191919')
    ax.set_xticks(range(len(activities)))
    ax.set_xticklabels([ACTIVITY_KO[a] for a in activities])
    ax.set_yticks(range(len(zones)))
    ax.set_yticklabels([ZONE_KO[z] for z in zones])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title('구역별 활동량 (인·초, 괄호는 구역 내 비율)', loc='left')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- video

class ActivityPanel:
    """Current number of people per activity, drawn beside the map."""

    def __init__(self, height, width=250):
        self.height, self.width = height, width
        self.font, _ = _font(20)
        self.title, _ = _font(26)
        self.cache = {}

    def render(self, rows):
        counts = Counter(r['activity'] for r in rows)
        key = tuple(counts[a] for a in ACTIVITIES)
        if key not in self.cache:
            self.cache = {key: self._draw(counts)}
        return self.cache[key]

    def _draw(self, counts):
        image = Image.new('RGB', (self.width, self.height), (246, 244, 242))
        draw = ImageDraw.Draw(image)
        dark, rule = (40, 40, 40), (205, 205, 205)
        left, right, top, row = 18, self.width - 18, 24, 44
        draw.text((left, top), '현재 활동', font=self.title, fill=dark)
        top += 60
        draw.line((left, top, right, top), fill=rule, width=1)
        for activity in ACTIVITIES:
            middle = top + row // 2
            draw.rectangle((left, middle - 8, left + 16, middle + 8), fill=ACTIVITY_HEX[activity])
            draw.text((left + 28, middle), ACTIVITY_KO[activity], font=self.font, fill=dark, anchor='lm')
            draw.text((right, middle), f'{counts[activity]}명', font=self.font, fill=dark, anchor='rm')
            top += row
            draw.line((left, top, right, top), fill=rule, width=1)
        draw.line((0, 0, 0, self.height), fill=rule)
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def map_rows(rows):
    """CSV rows -> the numeric records map_visualizer.render expects."""
    out = []
    for r in rows:
        x, y = num(r['x_m']), num(r['y_m'])
        if not np.isfinite([x, y]).all():
            continue
        m = dict(r, frame=int(float(r['frame'])), x_m=x, y_m=y, global_id=int(r['global_id']),
                 segment=r['segment'], team=r.get('team') or 'Unknown')
        for key in ('speed_mps', 'vx_mps', 'vy_mps'):
            value = num(r[key])
            m[key] = value if np.isfinite(value) else 0.
        ids = (r.get('overlap_ids') or '').strip()
        if ids:
            m['overlap_ids'] = tuple(ast.literal_eval(ids))
        else:
            m.pop('overlap_ids', None)
        out.append(m)
    return out


# ---------------------------------------------------------------- entry points

def annotate(rows, fps, start, zones, out_dir, cfg=None):
    """Label ``rows`` in place and write segments, summaries and charts to ``out_dir``.

    Adds EXTRA_FIELDS to every row. Returns the zone x activity summary.
    """
    if not rows:
        return []
    cfg = cfg or load_settings()
    people = classify(rows, zones, fps, cfg)
    n_frames = max(r['_frame'] for r in rows) + 1
    out_dir.mkdir(parents=True, exist_ok=True)
    segs = segments(people, fps, cfg['gap_s'])
    write_csv(out_dir / 'activity_segments.csv', segs,
              ['global_id', 'activity', 'activity_label', 'zone', 'start_s', 'end_s', 'duration_s',
               'frames', 'mean_speed_mps'])
    counts = per_frame_counts(rows)
    summary = zone_summary(rows, counts, n_frames, fps)
    write_csv(out_dir / 'zone_activity_summary.csv', summary,
              ['zone', 'zone_label', 'activity', 'activity_label', 'person_seconds', 'mean_people',
               'peak_people', 'people', 'share_of_zone_pct'])
    plt = setup_matplotlib()
    plot_person_timeline(plt, segs, out_dir / 'activity_timeline.png', start + n_frames / fps)
    plot_zone_timeline(plt, counts, n_frames, fps, start, out_dir / 'zone_activity_timeline.png')
    plot_heatmap(plt, summary, out_dir / 'zone_activity_heatmap.png')
    for r in rows:  # internal working values must not reach the CSV
        for key in ('_frame', '_t', '_x', '_y', '_nb'):
            r.pop(key, None)
    print(f'Activity: {len(people)} people, {len(segs)} segments')
    for s in summary:
        if s['zone'] == 'all':
            print(f"  {s['activity']:<16} {s['person_seconds']:>8.1f} person-s  "
                  f"mean {s['mean_people']:.1f}  peak {s['peak_people']}  ({s['share_of_zone_pct']}%)")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--map-dir', type=Path, default=OUTPUT / 'map',
                   help='Map folder to update in place (final_tracks.csv, final_map.mp4, charts)')
    p.add_argument('--no-video', action='store_true', help='Keep the existing final_map.mp4')
    p.add_argument('--preview', action='store_true')
    a = p.parse_args()
    tracks = a.map_dir / 'final_tracks.csv'
    if not tracks.is_file():
        p.error(f'{tracks} not found. Run src/map_main.py first.')
    rows, fields = read_csv(tracks)
    if not rows:
        p.error('final_tracks.csv has no rows')
    mapping = a.map_dir / 'global_id_mapping.json'
    meta = json.loads(mapping.read_text(encoding='utf-8')) if mapping.is_file() else {}
    fps = float(meta.get('fps') or 20)
    start = float(meta.get('start_s') or 0)
    config_path = a.map_dir / 'field_map_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.is_file() else {}
    annotate(rows, fps, start, load_zones(config), a.map_dir)
    write_csv(tracks, rows, fields + [f for f in EXTRA_FIELDS if f not in fields])
    background = a.map_dir / 'field_map.png'
    if a.no_video or not config or not background.is_file():
        return
    from map_visualizer import render
    bg = cv2.imdecode(np.fromfile(str(background), np.uint8), cv2.IMREAD_COLOR)
    records = map_rows(rows)
    render(bg, config, records, max(r['frame'] for r in records) + 1, fps, a.map_dir, start, a.preview,
           name='final_map', color_mode='activity', save_trajectory=False,
           side_panel=ActivityPanel(config['height']))
    print(f'Updated {a.map_dir}')


if __name__ == '__main__':
    main()
