"""Per-area head-count table drawn beside the field maps."""
import ast
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from field_geometry import ZONES, dimensions, field_regions, zone_of

KOREAN = {'title': '현재 인원', 'soccer': '축구장', 'basketball': '농구장', 'track': '트랙',
          'other': '기타', 'total': '전체', 'unit': '명', 'area': '구역', 'count': '인원'}
ENGLISH = {'title': 'People now', 'soccer': 'Soccer', 'basketball': 'Basketball', 'track': 'Track',
           'other': 'Other', 'total': 'Total', 'unit': '', 'area': 'Area', 'count': 'Count'}
# Swatches match the map fill colours (BGR).
SWATCH = {'soccer': (76, 137, 80), 'basketball': (96, 118, 190), 'track': (105, 135, 184),
          'other': (154, 166, 156)}
FONT_FILES = ('C:/Windows/Fonts/malgun.ttf', '/usr/share/fonts/truetype/nanum/NanumGothic.ttf',
              '/System/Library/Fonts/AppleSDGothicNeo.ttc')


def load_zones(config):
    """World polygons for each counted area, from the map config or the site config."""
    polygons = config.get('zones_m')
    if polygons is None:
        polygons = field_regions(dimensions())
    return {name: np.asarray(polygon, np.float32) for name, polygon in polygons.items()}


def people_in(row):
    """How many people a rendered map marker stands for (overlap markers carry several)."""
    ids = row.get('overlap_ids')
    if isinstance(ids, str):
        ids = ast.literal_eval(ids) if ids.strip() else None
    return len(ids) if ids else 1


def count_zones(points, zones):
    """Count ``(xy, people)`` pairs per area."""
    counts = Counter({name: 0 for name in ZONES})
    for xy, people in points:
        counts[zone_of(xy, zones)] += people
    return counts


def _font(size):
    for path in FONT_FILES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size), KOREAN
    return ImageFont.load_default(), ENGLISH


class ZonePanel:
    """Render a fixed-size table; identical counts reuse the cached image."""

    def __init__(self, height, width=250):
        self.height, self.width = height, width
        self.font, self.text = _font(22)
        self.small, _ = _font(17)
        self.title, _ = _font(26)
        self.cache = {}

    def render(self, counts):
        key = tuple(counts[name] for name in ZONES)
        if key not in self.cache:
            self.cache = {key: self._draw(counts)}  # Keep only the latest image.
        return self.cache[key]

    def _draw(self, counts):
        image = Image.new('RGB', (self.width, self.height), (246, 244, 242))
        draw = ImageDraw.Draw(image)
        dark, muted, rule = (40, 40, 40), (110, 110, 110), (205, 205, 205)
        left, right, top, row = 18, self.width - 18, 24, 46
        draw.text((left, top), self.text['title'], font=self.title, fill=dark)
        top += 50
        draw.text((left, top), self.text['area'], font=self.small, fill=muted)
        draw.text((right, top), self.text['count'], font=self.small, fill=muted, anchor='ra')
        top += 28
        draw.line((left, top, right, top), fill=rule, width=1)
        for name in ZONES:
            middle = top + row // 2
            b, g, r = SWATCH[name]
            draw.rectangle((left, middle - 8, left + 16, middle + 8), fill=(r, g, b))
            draw.text((left + 28, middle), self.text[name], font=self.font, fill=dark, anchor='lm')
            draw.text((right, middle), f"{counts[name]}{self.text['unit']}", font=self.font,
                      fill=dark, anchor='rm')
            top += row
            draw.line((left, top, right, top), fill=rule, width=1)
        middle = top + row // 2
        draw.text((left, middle), self.text['total'], font=self.font, fill=dark, anchor='lm')
        draw.text((right, middle), f"{sum(counts[n] for n in ZONES)}{self.text['unit']}",
                  font=self.font, fill=dark, anchor='rm')
        draw.line((self.width - 1, 0, self.width - 1, self.height), fill=rule)
        draw.line((0, 0, 0, self.height), fill=rule)
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def attach(image, panel):
    """Place the table to the right of the map frame."""
    return np.hstack((image, panel))
