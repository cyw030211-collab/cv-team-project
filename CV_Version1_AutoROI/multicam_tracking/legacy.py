"""Controlled ablations of the current baseline's cross-camera matching cost."""

import inspect
import sys
from pathlib import Path

from .numerics import cosine, mahalanobis

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import improved_tracks


def run(rows, start, end, fps, config, method="Baseline"):
    original_appearance = improved_tracks.appearance_cost

    def appearance(a, b):
        cost = original_appearance(a, b)
        if method == "C":
            value = cosine(a.get("embedding"), b.get("embedding"))
            if value is not None:
                cost = max(cost, value)
        return cost

    source = inspect.getsource(improved_tracks.combine)
    if method == "A":
        old = "if distance>gate:"
        assert source.count(old) == 1
        source = source.replace(
            old,
            "nis = mapped_distance(w,z,point(w)+v*dt-point(z))\n"
            "                if distance>2.0 or nis>9.21:",
        )
        source = source.replace("distance/gate+.12", "np.sqrt(nis/9.21)+.12")

    def mapped_distance(a, b, delta):
        return mahalanobis(delta, a["R"] + b["R"])

    namespace = dict(
        improved_tracks.__dict__, appearance_cost=appearance, mapped_distance=mapped_distance
    )
    exec(compile(source, "baseline_ablation", "exec"), namespace)
    merged, n, mapping, links, stitched, ambiguous, duplicates = namespace["combine"](
        rows, start, end, fps, config
    )
    # Preserve the remote baseline's overlap/occlusion recovery as well.
    from trajectory_filter import smooth

    occlusions = {(r["before"], r["after"]) for r in stitched if not r["ambiguous"]}
    final = smooth(
        merged,
        fps,
        rts=True,
        max_speed=12,
        occlusion_links=occlusions,
        occlusion_gap=config.get("tracklet_long_gap_s", 2.0),
    )
    final = improved_tracks.retain_overlapping_tracks(final, merged, rows, mapping, start, fps, n)
    assignments = []
    for row in rows:
        frame = round((row["t"] - start) * fps)
        if row["key"] in mapping and 0 <= frame < n:
            assignments.append(
                dict(
                    frame=frame,
                    time_s=start + frame / fps,
                    camera=row["camera"],
                    local_key=row["key"],
                    global_id=mapping[row["key"]],
                    source_frame=row["frame_id"],
                    truth_id=row.get("truth_id", ""),
                )
            )
    for row in final:
        row.update(
            is_interpolated=int(row["status"] != "measured"),
            is_outlier=int(row["status"] == "rejected"),
        )
    return (
        final,
        mapping,
        assignments,
        [dict(event="baseline_link", **r) for r in links],
        ambiguous,
        duplicates,
    )
