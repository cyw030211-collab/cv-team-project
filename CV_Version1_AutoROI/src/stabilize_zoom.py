"""Align a Zoom video vertically to one of its frames and save a new MP4."""

import argparse
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def features(frame, detector, size):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gray.shape[::-1] != size:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return detector.detectAndCompute(gray, None)


def vertical_offset(reference, current, matcher, image_width):
    reference_points, reference_descriptors = reference
    current_points, current_descriptors = current
    if current_descriptors is None:
        return None

    pairs = [pair[0] for pair in matcher.knnMatch(current_descriptors, reference_descriptors, k=2)
             if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(pairs) < 12:
        return None

    source = np.float32([current_points[match.queryIdx].pt for match in pairs])
    target = np.float32([reference_points[match.trainIdx].pt for match in pairs])
    affine, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=2.5)
    if affine is None:
        return None
    keep = inliers.ravel().astype(bool)
    # Require support across the image so one moving player cannot drive the correction.
    if keep.sum() < 12 or np.ptp(target[keep, 0]) < 0.25 * image_width:
        return None
    return float(np.median(target[keep, 1] - source[keep, 1]))


def stabilize(source, output, reference_seconds):
    if source.resolve() == output.resolve():
        raise ValueError('Choose an output path different from the input video.')
    capture = cv2.VideoCapture(str(source))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f'Cannot read video or FPS: {source}')

        reference_index = round(reference_seconds * fps)
        capture.set(cv2.CAP_PROP_POS_FRAMES, reference_index)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f'Cannot read reference frame at {reference_seconds:g}s.')
        height, width = frame.shape[:2]
        analysis_width = min(width, 960)
        analysis_height = max(1, round(height * analysis_width / width))
        analysis_size = (analysis_width, analysis_height)
        detector = cv2.ORB_create(nfeatures=1800)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        reference = features(frame, detector, analysis_size)
        if reference[1] is None or len(reference[0]) < 12:
            raise ValueError('Too few reference features. Choose a clearer frame with --reference-seconds.')

        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        output.parent.mkdir(parents=True, exist_ok=True)
        encoded = output.with_name(f".{output.stem}.{uuid4().hex}.mp4")
        try:
            writer = cv2.VideoWriter(str(encoded), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            try:
                if not writer.isOpened():
                    raise ValueError('Cannot open the MP4 video writer.')
                offsets = []
                skipped = 0
                previous = 0.0
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    offset = 0.0 if len(offsets) == reference_index else vertical_offset(
                        reference, features(frame, detector, analysis_size), matcher, analysis_width
                    )
                    if offset is None:
                        skipped += 1
                    else:
                        previous = offset * height / analysis_height
                    offsets.append(previous)
                    matrix = np.float32([[1, 0, 0], [0, 1, previous]])
                    writer.write(cv2.warpAffine(frame, matrix, (width, height)))
            finally:
                writer.release()
            if not offsets or skipped >= len(offsets) - 1:
                raise ValueError('Could not align enough frames. Try another reference frame.')
            encoded.replace(output)
        finally:
            encoded.unlink(missing_ok=True)
    finally:
        capture.release()

    print(f'Saved {len(offsets)} frames to {output}')
    print(f'Vertical correction: {min(offsets):+.1f} to {max(offsets):+.1f} px; '
          f'previous correction reused on {skipped} frames.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Output contains video only.')
    parser.add_argument('--input', type=Path, default=ROOT / 'input' / 'version1_zoom.mp4')
    parser.add_argument('--output', type=Path, default=ROOT / 'output' / 'stabilized' / 'version1_zoom_stabilized.mp4')
    parser.add_argument('--reference-seconds', type=float, default=0.0)
    args = parser.parse_args()
    if not np.isfinite(args.reference_seconds) or args.reference_seconds < 0:
        parser.error('--reference-seconds must be finite and nonnegative.')
    try:
        stabilize(args.input, args.output, args.reference_seconds)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
