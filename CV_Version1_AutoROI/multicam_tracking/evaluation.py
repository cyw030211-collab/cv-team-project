"""Label-dependent identity metrics separated from descriptive output statistics."""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

ACCURACY_KEYS = (
    "duplicate_rate",
    "false_merge_rate",
    "id_switches",
    "idf1",
    "fragmentations",
    "count_mae",
    "position_rmse_m",
)


def descriptive(rows, assignments, frame_count, elapsed_s):
    measured = [r for r in rows if r.get("status") == "measured"]
    visible = [
        r
        for r in rows
        if r.get("observed", 1)
        and r.get("status") not in ("rejected", "interpolated", "occluded_overlap")
    ]
    counts = Counter(int(r["frame"]) for r in visible)
    groups = defaultdict(list)
    for r in visible:
        groups[int(r["global_id"])].append(r)
    jumps = []
    fragments = 0
    for values in groups.values():
        values.sort(key=lambda r: int(r["frame"]))
        for a, b in zip(values, values[1:], strict=False):
            gap = int(b["frame"]) - int(a["frame"])
            fragments += int(gap > 1)
            if gap == 1:
                jumps.append(float(np.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"])))
    close_pairs = 0
    by_frame = defaultdict(list)
    for r in visible:
        by_frame[int(r["frame"])].append(r)
    for values in by_frame.values():
        xy = np.array([[r["x_m"], r["y_m"]] for r in values])
        if len(xy) > 1:
            distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
            close_pairs += int(np.count_nonzero(np.triu(distances < 0.75, 1)))
    key_gids = defaultdict(set)
    for a in assignments:
        key_gids[a["local_key"]].add(a["global_id"])
    return dict(
        accuracy={k: None for k in ACCURACY_KEYS},
        accuracy_reason="No real ground-truth labels provided",
        descriptive=dict(
            assigned_ids=len(groups),
            measured_rows=len(measured),
            visible_rows=len(visible),
            tentative_rows=sum(r.get("status") == "tentative" for r in visible),
            mean_visible_ids=float(sum(counts.values()) / frame_count),
            peak_visible_ids=max(counts.values(), default=0),
            close_pairs_under_075m=close_pairs,
            source_aliases=len(key_gids),
            source_aliases_with_multiple_gids=sum(len(v) > 1 for v in key_gids.values()),
            output_gaps=fragments,
            jump_p95_m=float(np.percentile(jumps, 95)) if jumps else None,
            duplicate_output_keys=len(visible)
            - len({(r["frame"], r["global_id"]) for r in visible}),
            tracking_seconds=elapsed_s,
            tracking_fps=frame_count / max(elapsed_s, 1e-9),
        ),
    )


def accuracy(rows, truth, assignments=(), radius_m=1.5):
    """Ground truth must enumerate all visible people in every evaluated frame.

    IDF1 uses global maximum-weight identity assignment after frame-wise spatial
    matching. Unmatched output and ground-truth detections remain FP/FN.
    """
    gt_by = defaultdict(list)
    pred_by = defaultdict(list)
    for row in truth:
        gt_by[int(row["frame"])].append(row)
    for row in rows:
        if (
            row.get("status", "measured") in ("measured", "tentative")
            and int(row["frame"]) in gt_by
        ):
            pred_by[int(row["frame"])].append(row)
    confusion = Counter()
    last = {}
    was_matched = {}
    fragmentations = switches = duplicates = 0
    errors = []
    count_errors = []
    pred_total = gt_total = 0
    for frame, gt in sorted(gt_by.items()):
        pred = pred_by[frame]
        pred_total += len(pred)
        gt_total += len(gt)
        count_errors.append(abs(len(pred) - len(gt)))
        matched = set()
        if gt and pred:
            a = np.array([[float(r["x_m"]), float(r["y_m"])] for r in gt])
            b = np.array([[float(r["x_m"]), float(r["y_m"])] for r in pred])
            distances = np.linalg.norm(a[:, None] - b[None, :], axis=2)
            nearest = distances.argmin(axis=0)
            duplicates += sum(
                max(0, int(np.count_nonzero((nearest == i) & (distances[i] <= radius_m))) - 1)
                for i in range(len(gt))
            )
            for i, j in zip(
                *linear_sum_assignment(np.where(distances <= radius_m, distances, 1e6)), strict=True
            ):
                if distances[i, j] > radius_m:
                    continue
                identity = str(gt[i]["gt_id"])
                gid = int(pred[j]["global_id"])
                matched.add(identity)
                confusion[identity, gid] += 1
                errors.append(float(distances[i, j]) ** 2)
                if identity in last and last[identity][1] != gid:
                    switches += 1
                if identity in was_matched and not was_matched[identity]:
                    fragmentations += 1
                last[identity] = (frame, gid)
        for row in gt:
            identity = str(row["gt_id"])
            was_matched[identity] = identity in matched
    gt_ids = sorted({k[0] for k in confusion})
    pred_ids = sorted({k[1] for k in confusion})
    matrix = np.zeros((len(gt_ids), len(pred_ids)), int)
    for (a, b), n in confusion.items():
        matrix[gt_ids.index(a), pred_ids.index(b)] = n
    idtp = int(matrix[linear_sum_assignment(-matrix)].sum()) if matrix.size else 0
    provenance = defaultdict(set)
    for row in assignments:
        if row.get("truth_id", "") != "" and row.get("status") != "rejected":
            provenance[int(row["frame"]), int(row["global_id"])].add(str(row["truth_id"]))
    false_merges = sum(len(ids) > 1 for ids in provenance.values())
    return dict(
        duplicate_rate=duplicates / max(gt_total, 1),
        false_merge_rate=false_merges / max(len(provenance), 1) if provenance else None,
        id_switches=switches,
        idf1=2 * idtp / max(gt_total + pred_total, 1),
        fragmentations=fragmentations,
        count_mae=float(np.mean(count_errors)) if count_errors else None,
        position_rmse_m=float(np.sqrt(np.mean(errors))) if errors else None,
        idtp=idtp,
        idfp=pred_total - idtp,
        idfn=gt_total - idtp,
        label_assumptions=(
            "All visible people enumerated in each evaluated frame; spatial gate 1.5m"
        ),
    )
