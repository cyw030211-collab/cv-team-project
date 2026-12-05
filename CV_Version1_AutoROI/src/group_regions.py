"""Separate persistent peaks in a group-evidence field and follow their regions."""
import colorsys
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


@dataclass
class Region:
    label: int
    center: np.ndarray  # metres, in map-image axis order (row, column)
    core: np.ndarray
    direction: np.ndarray


def segment_regions(surface, spacing, cell_m, positions, directions):
    """Seed the watershed only at supported peaks with a sufficiently deep saddle."""
    neighborhood = np.ones((3, 3), dtype=bool)
    maxima = (surface >= .30) & (surface == ndimage.maximum_filter(surface, size=3))
    plateaus, count = ndimage.label(maxima, neighborhood)
    seeds = np.zeros(surface.shape, np.int32)
    if not count or len(positions) < 2:
        return seeds, []
    peaks = ndimage.maximum_position(surface, plateaus, range(1, count+1))
    accepted = []
    for peak in sorted(peaks, key=lambda p: -surface[p]):
        distance = np.linalg.norm((positions-peak)*spacing, axis=1)
        if np.count_nonzero(distance <= 1.8*cell_m) < 2:
            continue
        # Peaks connected above the lower peak minus 0.10 constitute one summit.
        islands, _ = ndimage.label(surface >= surface[peak]-.10, neighborhood)
        if any(islands[p] == islands[peak] or np.linalg.norm((np.subtract(p,peak))*spacing)<cell_m
               for p in accepted):
            continue
        accepted.append(peak)
        seeds[peak] = len(accepted)
    if not accepted:
        return seeds, []
    relief = np.rint(65535*(1-np.clip(surface,0,1))).astype(np.uint16)
    labels = ndimage.watershed_ift(relief, seeds, structure=neighborhood)
    regions = []
    for label, peak in enumerate(accepted, 1):
        core = (labels == label) & (surface >= max(.22, .65*surface[peak]))
        center = np.average(np.argwhere(core), axis=0, weights=surface[core]) * spacing
        rows, cols = positions.T
        votes = directions[core[rows,cols]]
        direction = votes.mean(axis=0) if len(votes) else np.zeros(2)
        regions.append(Region(label, center, core, direction))
    return labels, regions


@dataclass
class Track:
    region: Region
    velocity: np.ndarray
    last_frame: int
    streak: int = 1
    group_id: int = 0
    hue: float = 0.


class RegionTracker:
    def __init__(self, fps, cell_m):
        self.fps = fps
        self.cell_m = cell_m
        self.confirm_frames = max(2, round(.4*fps))
        self.memory_frames = max(self.confirm_frames, round(1.5*fps))
        self.tracks = []
        self.next_id = 1

    def confirm(self, track):
        if track.group_id or track.streak < self.confirm_frames:
            return
        track.group_id = self.next_id
        self.next_id += 1
        # Maximize hue separation from all other live identities (including temporarily lost ones).
        hues = [t.hue for t in self.tracks if t.group_id and t is not track]
        choices = ((track.group_id-1)*.382 + np.arange(36)/36) % 1
        if hues:
            gaps = np.abs(choices[:,None]-hues)
            track.hue = choices[np.minimum(gaps,1-gaps).min(axis=1).argmax()]
        else:
            track.hue = choices[0]

    def update(self, frame, regions):
        self.tracks = [t for t in self.tracks if frame-t.last_frame <=
                       (self.memory_frames if t.group_id else 1)]
        costs = np.full((len(self.tracks),len(regions)), 3.)
        shares = np.zeros_like(costs)
        for i, track in enumerate(self.tracks):
            dt = (frame-track.last_frame)/self.fps
            predicted = track.region.center+track.velocity*dt
            for j, region in enumerate(regions):
                distance = np.linalg.norm(region.center-predicted)
                gate = 1.6*self.cell_m + 6*dt
                if distance > gate:
                    continue
                intersection = np.count_nonzero(region.core & track.region.core)
                shares[i,j] = intersection / track.region.core.sum()
                iou = intersection / np.count_nonzero(region.core | track.region.core)
                turn = np.linalg.norm(region.direction-track.region.direction)/2
                costs[i,j] = distance/gate + .40*(1-iou) + .40*turn

        # When two established cores collapse into one peak, withhold the
        # identity of that region and keep both motion histories for the split.
        established = np.array([bool(t.group_id) for t in self.tracks], dtype=bool)
        ambiguous = set()
        for j in range(len(regions)):
            swallowed = established & (shares[:,j]>.40) & ((shares>.25).sum(axis=1)==1)
            if swallowed.sum() >= 2:
                ambiguous.add(j)
                costs[:,j] = 3.

        # One dummy column per track allows an unmatched prediction.
        unmatched_cost = 1.35
        choices = np.hstack((costs,np.full((len(self.tracks),len(self.tracks)),unmatched_cost)))
        matched = {}
        for i,j in zip(*linear_sum_assignment(choices)):
            if j>=len(regions) or costs[i,j]>=unmatched_cost:
                continue
            track,region = self.tracks[i],regions[j]
            elapsed = frame-track.last_frame
            dt = elapsed/self.fps
            v = (region.center-track.region.center)/dt
            speed = np.linalg.norm(v)
            if speed>9:
                v *= 9/speed
            inertia = np.exp(-dt/.40)
            track.velocity = inertia*track.velocity+(1-inertia)*v
            track.streak = track.streak+1 if elapsed==1 else 1
            track.last_frame,track.region = frame,region
            matched[j] = track
        colors = {}
        for j,region in enumerate(regions):
            if j in ambiguous:
                continue
            if j not in matched:
                track = Track(region,np.zeros(2),frame)
                self.tracks.append(track)
            else:
                track = matched[j]
            self.confirm(track)
            if track.group_id:
                rgb = colorsys.hsv_to_rgb(track.hue,.82,.72)
                colors[region.label] = (track.group_id,tuple(round(v*255) for v in rgb[::-1]))
        return colors
