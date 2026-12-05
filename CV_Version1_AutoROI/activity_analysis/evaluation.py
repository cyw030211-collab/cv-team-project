"""Label-dependent metrics are restricted to explicitly labelled input."""

import math
from collections import Counter, defaultdict
from itertools import combinations


def classification_metrics(expected, predicted):
    if len(expected) != len(predicted):
        raise ValueError("Prediction and truth length mismatch")
    matrix = Counter(zip(expected, predicted, strict=True))
    labels = sorted(set(expected) | set(predicted))
    per_class = []
    for label in labels:
        tp = matrix[label, label]
        fp = sum(v for (a, b), v in matrix.items() if b == label and a != label)
        fn = sum(v for (a, b), v in matrix.items() if a == label and b != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_class.append(
            dict(
                label=label,
                support=sum(a == label for a in expected),
                precision=precision,
                recall=recall,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            )
        )
    supported = [r for r in per_class if r["support"]]
    return dict(
        per_class=per_class,
        macro_f1=sum(r["f1"] for r in supported) / len(supported) if supported else None,
        confusion_matrix=[
            dict(expected=a, predicted=b, count=n) for (a, b), n in sorted(matrix.items())
        ],
    )


def descriptive(result, elapsed_s, input_rows):
    people = result["people"]
    assigned = [r for r in people if r["cluster_id"]]
    previous = {}
    switches = 0
    for row in assigned:
        key = row["segment_key"]
        if key in previous and previous[key] != row["cluster_id"]:
            switches += 1
        previous[key] = row["cluster_id"]
    return dict(
        output_measured_rows=len(people),
        input_measured_rows=input_rows,
        observation_preservation=len(people) / input_rows if input_rows else 1.0,
        activity_counts=dict(Counter(r["activity"] for r in people)),
        action_counts=dict(Counter(r["action"] for r in people)),
        abstention_fraction=sum(r["activity"] == "unknown" for r in people) / len(people)
        if people
        else None,
        group_assigned_rows=len(assigned),
        distinct_detected_global_ids=len({r["global_id"] for r in people}),
        actual_people_count=None,
        membership_group_changes=switches,
        lifecycle_event_counts=dict(Counter(e["event"] for e in result["events"])),
        elapsed_s=elapsed_s,
        rows_per_second=len(people) / elapsed_s if elapsed_s else None,
        real_activity_precision=None,
        real_activity_recall=None,
        real_activity_f1=None,
        accuracy_status="unavailable_without_ground_truth",
    )


def score_synthetic(result, truth, warmup_s=12.0):
    expected, predicted = [], []
    per_frame = defaultdict(list)
    for row in result["people"]:
        if row["time_s"] < warmup_s:
            continue
        label, group = truth[row["frame"], row["global_id"]]
        expected.append(label)
        predicted.append(row["activity"])
        per_frame[row["frame"]].append((row["global_id"], group, row["cluster_id"]))
    tp = fp = fn = 0
    for rows in per_frame.values():
        for a, b in combinations(rows, 2):
            real = a[1] is not None and a[1] == b[1]
            guess = a[2] is not None and a[2] == b[2]
            tp += real and guess
            fp += not real and guess
            fn += real and not guess
    return dict(
        **classification_metrics(expected, predicted),
        pair_precision=tp / (tp + fp) if tp + fp else None,
        pair_recall=tp / (tp + fn) if tp + fn else None,
        pair_f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        pair_tp=tp,
        pair_fp=fp,
        pair_fn=fn,
        abstention_fraction=predicted.count("unknown") / len(predicted) if predicted else None,
        label_source="synthetic_generator",
        warmup_s=warmup_s,
    )


def speed_comparison(source_rows, improved):
    saved = {
        (int(r["frame"]), int(r["global_id"])): r for r in source_rows if r["status"] == "measured"
    }
    diffs = defaultdict(list)
    previous = {}
    for r in improved["people"]:
        raw = saved.get((r["frame"], r["global_id"]))
        if not raw or r["speed_mps"] is None:
            continue
        try:
            value = float(raw["speed_mps"])
        except (ValueError, KeyError):
            continue
        if not math.isfinite(value):
            continue
        diffs["ls_minus_upstream_mps"].append(r["speed_mps"] - value)
        diffs["interval_minus_upstream_mps"].append(r["interval_speed_mps"] - value)
        key = r["segment_key"]
        if key in previous:
            before = previous[key]
            if r["frame"] == before[0] + 1:
                diffs["ls_adjacent_abs_change_mps"].append(abs(r["speed_mps"] - before[1]))
                diffs["upstream_adjacent_abs_change_mps"].append(abs(value - before[2]))
        previous[key] = (r["frame"], r["speed_mps"], value)
    return {
        name: dict(
            n=len(values),
            mean=sum(values) / len(values),
            rms=math.sqrt(sum(v * v for v in values) / len(values)),
        )
        for name, values in diffs.items()
        if values
    }
