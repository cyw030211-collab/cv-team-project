from pathlib import Path

import cv2 as cv
import numpy as np


data_dir = Path(__file__).resolve().parent / '3dv_data'
input_path = data_dir / 'wide_1.mp4'
output_path = data_dir / 'wide_1_stabilized.mp4'

video = cv.VideoCapture(str(input_path))
writer = None
try:
    if not video.isOpened():
        raise RuntimeError(f'Cannot open input video: {input_path}')

    valid, reference = video.read()
    if not valid:
        raise RuntimeError(f'Cannot read the first frame: {input_path}')

    gray_ref = cv.cvtColor(reference, cv.COLOR_BGR2GRAY)
    pts_ref = cv.goodFeaturesToTrack(gray_ref, 2000, 0.01, 10)
    if pts_ref is None or len(pts_ref) < 4:
        raise RuntimeError('The reference frame needs at least four feature points.')

    height, width = reference.shape[:2]
    fps = video.get(cv.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        raise RuntimeError(f'Cannot read the input frame rate: {input_path}')

    writer = cv.VideoWriter(str(output_path), cv.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot open output video: {output_path}')

    # The first frame is the reference, so it needs no warp.
    writer.write(reference)
    last_homography = np.eye(3)

    while True:
        valid, img = video.read()
        if not valid:
            break

        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        pts, status, _ = cv.calcOpticalFlowPyrLK(gray_ref, gray, pts_ref, None)
        preview = img.copy()
        if pts is not None and status is not None:
            tracked = status.ravel() == 1
            current_points = pts[tracked]
            reference_points = pts_ref[tracked]
            if len(current_points) >= 4:
                homography, inliers = cv.findHomography(current_points, reference_points, cv.RANSAC)
                if homography is not None:
                    last_homography = homography
                    for pt, pt_ref, inlier in zip(current_points, reference_points, inliers.ravel()):
                        color = (0, 0, 255) if inlier else (0, 127, 0)
                        cv.line(preview, pt.ravel().astype(int), pt_ref.ravel().astype(int), color)

        warp = cv.warpPerspective(img, last_homography, (width, height))
        writer.write(warp)
        cv.imshow('2D Video Stabilization', np.hstack((preview, warp)))
        key = cv.waitKey(1)
        if key == ord(' '):
            key = cv.waitKey()
        if key == 27:
            break
finally:
    video.release()
    if writer is not None:
        writer.release()
    cv.destroyAllWindows()

print(f'Saved stabilized video: {output_path}')
