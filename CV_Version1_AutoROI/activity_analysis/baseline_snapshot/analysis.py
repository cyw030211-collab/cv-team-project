"""Spatial grouping, continuity, and observation-only occupancy."""
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from dataset import contains, distance


def dbscan(points, eps, minimum):
    if not len(points):
        return []
    neighbors = cKDTree(points).query_ball_point(points, eps, return_sorted=True)
    labels = [-1] * len(points)
    core = [len(indices) >= minimum for indices in neighbors]
    groups = []
    for index, is_core in enumerate(core):
        if not is_core or labels[index] >= 0:
            continue
        label = len(groups)
        labels[index] = label
        group = [index]
        queue = deque([index])
        while queue:
            for next_index in neighbors[queue.popleft()]:
                if labels[next_index] >= 0:
                    continue
                labels[next_index] = label
                group.append(next_index)
                if core[next_index]:
                    queue.append(next_index)
        groups.append(group)
    return groups


def possible_people(people, ambiguity):
    """Only logged simultaneous alternatives, at most one overlap per view per ID."""
    camera_ids = {camera: sorted(o.global_id for o in people if o.camera == camera)
                  for camera in ("wide", "zoom")}
    wide, zoom = camera_ids.values()
    evidence = np.array(
        [[tuple(sorted((a, b))) in ambiguity for b in zoom] for a in wide], dtype=bool
    )
    possible_pairs = 0
    if evidence.size:
        a, b = linear_sum_assignment(evidence, maximize=True)
        possible_pairs = int(evidence[a, b].sum())
    return len(people) - possible_pairs, len(people), possible_pairs


def cell(xy, size):
    return math.floor(xy[0] / size), math.floor(xy[1] / size)


def shape_metrics(people):
    points = np.array([o.xy for o in people], np.float64)
    center = points.mean(axis=0)
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
    if len(points) < 3:
        return center, hull, None, 0.0, None
    covariance = (points - center).T @ (points - center) / len(points)
    values, vectors = np.linalg.eigh(covariance)
    ellipse, ellipse_area = None, None
    if values[0] > 1e-8:
        radii = np.sqrt(values)
        whitened = ((points - center) @ vectors) / radii
        radii *= np.quantile(np.linalg.norm(whitened, axis=1), 0.9)
        angle = np.linspace(0, 2 * np.pi, 48)
        ellipse = center + (np.column_stack((np.cos(angle), np.sin(angle))) * radii) @ vectors.T
        ellipse_area = float(np.pi * np.prod(radii))
    return center, hull, ellipse, float(cv2.contourArea(hull)), ellipse_area


@dataclass
class Track:
    id: str
    first_s: float
    last_s: float
    center: np.ndarray
    members: set
    history: deque = field(default_factory=deque)
    cells: Counter = field(default_factory=Counter)
    observed_s: float = 0.0
    frames: int = 0
    max_people: int = 0

    def update(self, timestamp, weight, center, members, current_cells, recent_s):
        self.last_s, self.center, self.members = timestamp, center, members
        self.frames += 1
        self.observed_s += weight
        self.max_people = max(self.max_people, len(members))
        self.history.append((timestamp, current_cells))
        self.cells.update(current_cells)
        while self.history and timestamp - self.history[0][0] >= recent_s:
            _, old = self.history.popleft()
            self.cells.subtract(old)
        self.cells = +self.cells


class GroupTracker:
    def __init__(self, options):
        self.options = options
        self.active = defaultdict(list)
        self.created = Counter()
        self.tracks = {}

    def link(self, zone, candidates, timestamp):
        zone_id = zone["id"]
        active = [t for t in self.active[zone_id] if timestamp - t.last_s <= self.options["cluster_hold_s"]]
        self.active[zone_id] = active
        links = {}
        if active and candidates:
            if zone["kind"] == "pitch":
                links[0] = active[0]
            else:
                gate = self.options["cluster_link_m"]
                costs = np.full((len(active), len(candidates)), 100.0)
                for i, track in enumerate(active):
                    for j, (center, members) in enumerate(candidates):
                        movement = float(np.linalg.norm(center - track.center))
                        overlap = len(members & track.members) / len(members | track.members)
                        if movement <= gate and (overlap > 0 or movement <= gate / 2):
                            costs[i, j] = movement / gate + (1 - overlap)
                ii, jj = linear_sum_assignment(costs)
                for i, j in zip(ii, jj):
                    score = costs[i, j]
                    alternatives = np.r_[np.delete(costs[i], j), np.delete(costs[:, j], i)]
                    if score < 100 and (not len(alternatives) or alternatives.min() - score >= .2):
                        links[j] = active[i]
        for index, (center, members) in enumerate(candidates):
            if index not in links:
                self.created[zone_id] += 1
                key = f"{zone_id}-{self.created[zone_id]:02d}"
                track = Track(key, timestamp, timestamp, center, members)
                links[index] = track
                active.append(track)
                self.tracks[key] = (zone_id, track)
        return links


class CourtUsage:
    def __init__(self, options):
        self.options = options
        self.recent = defaultdict(deque)
        self.last = defaultdict(dict)
        self.crossings = defaultdict(deque)

    def update(self, zone, people, groups, timestamp, weight, sync_verified):
        name = zone["id"]
        states = {"court_state": "indeterminate", "court_reason": "geometry_or_observations_unavailable",
                  "left": None, "right": None, "left_person_s": None, "right_person_s": None,
                  "left_observed_s": None, "right_observed_s": None, "crossing_ids": None}
        if not zone["available"] or any(value is None for value in zone["halves"].values()):
            return states
        o = self.options
        sides = {}
        half_people = Counter()
        for person in people:
            distances = {k: distance(p, person.xy) for k, p in zone["halves"].items()}
            in_halves = [k for k, d in distances.items() if d >= 0]
            if len(in_halves) == 1:
                half = in_halves[0]
                half_people[half] += 1
                if distances[half] >= o["court_line_margin_m"]:
                    sides[(person.global_id, person.segment)] = (half, person.xy)
        left, right = (half_people[half] for half in ("left", "right"))
        split = {side for group in groups
                 if len(halves := {sides[key][0] for key in group if key in sides}) == 1
                 for side in halves}
        for key, (side, xy) in sides.items():
            previous = self.last[name].get(key)
            if previous and previous[0] != side:
                dt = timestamp - previous[1]
                speed_ok = 0 < dt <= o["court_cross_gap_s"] and (
                    np.linalg.norm(np.subtract(xy, previous[2])) <= dt * o["court_cross_max_speed_mps"])
                if speed_ok and sync_verified:
                    self.crossings[name].append((timestamp, key[0]))
            self.last[name][key] = (side, timestamp, xy)
        for key, (_, t, _) in list(self.last[name].items()):
            if timestamp - t > o["court_cross_gap_s"]:
                del self.last[name][key]
        recent, crossings = self.recent[name], self.crossings[name]
        recent.append((timestamp, weight, left, right, len(split) == 2))
        for queue in (recent, crossings):
            while queue and timestamp - queue[0][0] >= o["court_window_s"]:
                queue.popleft()
        known_crossers = len({gid for _, gid in crossings})
        total_weight = sum(w for _, w, *_ in recent)
        states.update(left=left, right=right, left_person_s=sum(w*l for _,w,l,_,_ in recent),
                      right_person_s=sum(w*r for _,w,_,r,_ in recent),
                      left_observed_s=sum(w for _,w,l,_,_ in recent if l),
                      right_observed_s=sum(w for _,w,_,r,_ in recent if r),
                      crossing_ids=known_crossers if sync_verified else None)
        if not people:
            state, reason = "no_use_observed", "no_measured_detection"
        elif not left and not right:
            state, reason = "indeterminate", "half_assignment_uncertain"
        elif not (left and right):
            state, reason = ("left_half" if left else "right_half"), "observed_in_one_half"
        elif not sync_verified:
            state, reason = "indeterminate", "saved_sync_unverified"
        else:
            two_halves = sum(w for _,w,l,r,_ in recent if l and r)
            independent = sum(w for _,w,l,r,s in recent if l and r and s)
            enough = total_weight >= o["court_window_s"] * .8
            fraction = o["court_two_half_fraction"]
            if enough and two_halves >= fraction*total_weight and known_crossers >= o["court_min_crossing_ids"]:
                state, reason = "full_court_likely", "persistent_both_halves_and_measured_crossings"
            elif enough and independent >= fraction*total_weight and known_crossers == 0:
                state, reason = "independent_halves_likely", "persistent_distinct_clusters_without_observed_crossing"
            else:
                state, reason = "indeterminate", "insufficient_temporal_or_crossing_evidence"
        states.update(court_state=state, court_reason=reason)
        return states


def analyze(data, zones, options):
    for key in ("eps_m", "grid_m", "recent_s", "cluster_hold_s", "cluster_link_m", "court_window_s",
                "court_cross_gap_s", "court_cross_max_speed_mps"):
        if not math.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if options["min_samples"] < 2 or not 0 < options["court_two_half_fraction"] <= 1:
        raise ValueError("Invalid cluster or court thresholds")
    tracker, courts = GroupTracker(options), CourtUsage(options)
    zone_rows, cluster_rows, frame_views, court_rows = [], [], [], []
    heat_people, heat_occupied = Counter(), Counter()
    checks = Counter()
    size = options["grid_m"]
    for frame in range(data["frame_count"]):
        timestamp = data["start"] + frame / data["fps"]
        weight = min(1 / data["fps"], max(0, data["end"] - timestamp))
        measured = data["observed"].get(frame, {})
        ambiguity = data["ambiguity"].get(frame, set())
        _, _, pairs = possible_people(list(measured.values()), ambiguity)
        checks["frames_with_possible_residual_duplicate"] += bool(pairs)
        checks["possible_pair_frame_sum_all_measured"] += pairs
        assigned, unassigned = defaultdict(list), []
        for person in measured.values():
            hits = [key for key, zone in zones.items() if zone["available"] and contains(zone, person.xy)]
            if len(hits) == 1:
                assigned[hits[0]].append(person)
            else:
                unassigned.append(person)
                checks["outside_available_zones" if not hits else "zone_overlap_unassigned"] += 1
        groups_view = []
        for key, zone in zones.items():
            people = assigned[key]
            lower, nominal, uncertain_pairs = possible_people(people, ambiguity)
            positions = [o.xy for o in people]
            if not people:
                partitions = []
            elif zone["kind"] == "pitch":
                partitions = [list(range(nominal))]
            else:
                partitions = dbscan(positions, options["eps_m"], options["min_samples"])
            members = [[people[i] for i in indices] for indices in partitions]
            shapes = [shape_metrics(group) for group in members]
            candidates = [(shape[0], {(o.global_id, o.segment) for o in group})
                          for group, shape in zip(members, shapes)]
            links = tracker.link(zone, candidates, timestamp)
            for index, group in enumerate(members):
                track = links[index]
                center, hull, ellipse, hull_area, ellipse_area = shapes[index]
                current_cells = {cell(o.xy, size) for o in group}
                track.update(timestamp,weight,center,candidates[index][1],current_cells,options["recent_s"])
                low, nominal_group, pairs_group = possible_people(group, ambiguity)
                row = dict(frame=frame,time_s=timestamp,zone=key,cluster_id=track.id,observed_ids=nominal_group,
                           conditional_min=low,possible_duplicate_pairs=pairs_group,center_x_m=float(center[0]),
                           center_y_m=float(center[1]),hull_m2=hull_area,ellipse_m2=ellipse_area,
                           current_grid_cells=len(current_cells),recent_grid_cells=len(track.cells),
                           recent_grid_m2=len(track.cells)*size*size,
                           observed_s=track.observed_s,span_s=timestamp-track.first_s+weight,
                           global_ids=" ".join(str(o.global_id) for o in group))
                cluster_rows.append(row)
                groups_view.append((row, group, hull, ellipse, tuple(track.cells)))
            if zone["available"]:
                counts = Counter(cell(o.xy, size) for o in people)
                for (x,y), count in counts.items():
                    heat_people[key,x,y] += count * weight
                    heat_occupied[key,x,y] += weight
            zone_rows.append(dict(frame=frame,time_s=timestamp,zone=key,available=zone["available"],
                                  observed_ids=nominal if zone["available"] else None,
                                  conditional_min=lower if zone["available"] else None,
                                  possible_duplicate_pairs=uncertain_pairs if zone["available"] else None,
                                  cluster_count=len(members) if zone["available"] else None,
                                  unclustered=(nominal - sum(map(len,members))) if zone["available"] else None,
                                  sample_s=weight if zone["available"] else None))
            if zone["kind"] == "court":
                info = courts.update(zone,people,[g for _,g in candidates],timestamp,weight,
                                     data["mapping"]["sync"]["verified_by_event"])
                court_rows.append(dict(frame=frame,time_s=timestamp,zone=key,**info))
        frame_views.append(dict(groups=groups_view, assigned=dict(assigned), unassigned=unassigned))
    return dict(zones=zone_rows,clusters=cluster_rows,courts=court_rows,views=frame_views,tracks=tracker.tracks,
                heat_people=heat_people,heat_occupied=heat_occupied,checks=checks)
