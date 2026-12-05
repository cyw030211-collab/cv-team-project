"""Optional CPU OSNet x0.25 extraction; no implicit download or random weights."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from ._vendor.osnet import osnet_x0_25
from .data import digest, load_manifest, read_csv, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new feature output")
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    classes = state["classifier.weight"].shape[0]
    model = osnet_x0_25(num_classes=classes, pretrained=False).eval()
    model.load_state_dict(state, strict=True)
    manifest = load_manifest(args.manifest)
    cache = dict(keys=[], frames=[], embeddings=[], hsv=[])
    batch, labels, histograms = [], [], []
    mean = np.array([0.485, 0.456, 0.406])[:, None, None]
    std = np.array([0.229, 0.224, 0.225])[:, None, None]

    def flush():
        if not batch:
            return
        with torch.inference_mode():
            embeddings = model(torch.from_numpy(np.stack(batch)))
            embeddings = torch.nn.functional.normalize(embeddings, dim=1).numpy()
        for (key, frame), embedding, hsv in zip(labels, embeddings, histograms, strict=True):
            cache["keys"].append(key)
            cache["frames"].append(frame)
            cache["embeddings"].append(embedding)
            cache["hsv"].append(hsv)
        batch.clear()
        labels.clear()
        histograms.clear()

    started = time.perf_counter()
    report = {}
    cameras = manifest.get("cameras", ["wide", "zoom"])
    for camera in cameras:
        folder = manifest["detections"] / camera
        meta = read_json(folder / f"{camera}_metadata.json")
        grouped = defaultdict(list)
        for r in read_csv(folder / f"{camera}_raw_tracks.csv"):
            frame = int(r["frame_id"])
            if frame % args.stride == 0 and float(r["confidence"]) >= 0.3:
                grouped[frame].append(r)
        path = Path(manifest.get("videos", {}).get(camera, meta["source"]))
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open feature source {path}")
        accepted = rejected = 0
        for index in range(int(meta["source_frame_count"])):
            if not cap.grab():
                raise ValueError(f"Video ended at {index}")
            if index not in grouped:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("Feature frame decode failed")
            for row in grouped[index]:
                x1, y1, x2, y2 = [round(float(row[k])) for k in ("x1", "y1", "x2", "y2")]
                h, w = frame.shape[:2]
                x1, x2 = np.clip([x1, x2], 0, w)
                y1, y2 = np.clip([y1, y2], 0, h)
                if y2 - y1 < 28 or x2 - x1 < 8:
                    rejected += 1
                    continue
                crop = frame[y1:y2, x1:x2]
                if cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 8:
                    rejected += 1
                    continue
                rgb = cv2.cvtColor(cv2.resize(crop, (128, 256)), cv2.COLOR_BGR2RGB)
                batch.append(((rgb.transpose(2, 0, 1) / 255.0 - mean) / std).astype(np.float32))
                labels.append((row["local_key"], index))
                hsv = cv2.cvtColor(crop[: max(1, round(len(crop) * 0.65))], cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel()
                histograms.append(hist / max(hist.sum(), 1))
                accepted += 1
                if len(batch) >= 32:
                    flush()
        cap.release()
        flush()
        report[camera] = dict(
            accepted_crops=accepted,
            rejected_small_or_blurred=rejected,
            video=str(path),
            video_sha256=digest(path),
        )
        print(camera, report[camera], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        keys=np.array(cache["keys"]),
        frames=np.array(cache["frames"]),
        embeddings=np.asarray(cache["embeddings"], np.float32).reshape(-1, 512),
        hsv=np.asarray(cache["hsv"], np.float32).reshape(-1, 32),
    )
    report.update(
        seconds=time.perf_counter() - started,
        model="osnet_x0_25",
        weights_sha256=digest(args.weights),
        training_dataset="Market1501",
        stride=args.stride,
        normalization="RGB ImageNet mean/std; 256x128; L2 normalized 512D",
        source_revision="f8cd150fdf77e8d9e1ed143b7f308c2c609ded50",
        npz_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
    )
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("FEATURES COMPLETE", flush=True)


if __name__ == "__main__":
    main()
