"""Shared metric field geometry. Left and right mean low and high world Y."""
import json
from pathlib import Path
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
