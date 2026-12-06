from pathlib import Path

import cv2 as cv
import numpy as np

data_dir = Path(__file__).resolve().parent.parent / 'data'
video_file = data_dir / 'wide.mp4'
back_file = data_dir / 'wide_back.png'

# 사람이 없는 프레임 번호(0부터 시작). None이면 영상 전체에서 샘플링한다.
empty_frame = None
max_samples = 200

video = cv.VideoCapture(str(video_file))
assert video.isOpened(), f'Cannot read the given video: {video_file}'


def read_frame(frame_number):
    if frame_number < 0 or not video.set(cv.CAP_PROP_POS_FRAMES, frame_number):
        raise ValueError(f'Cannot seek to frame {frame_number}')
    valid, frame = video.read()
    if not valid:
        raise ValueError(f'Cannot read frame {frame_number}')
    return frame


if empty_frame is None:
    frame_count = int(video.get(cv.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        raise ValueError(f'Cannot determine frame count: {video_file}')
    sample_indices = np.linspace(0, frame_count - 1, min(max_samples, frame_count), dtype=int)
    samples = np.stack([read_frame(index) for index in sample_indices])
    img_back = np.empty_like(samples[0])
    # 행 단위로 나누어 중앙값 계산의 임시 메모리 사용량을 제한한다.
    for top in range(0, img_back.shape[0], 64):
        rows = slice(top, top + 64)
        img_back[rows] = np.median(samples[:, rows], axis=0)
    del samples
else:
    img_back = read_frame(empty_frame)

video.release()

encoded, png = cv.imencode('.png', img_back)
if not encoded:
    raise OSError(f'Cannot encode background image: {back_file}')
back_file.write_bytes(png.tobytes())
print(f'Saved background: {back_file}')
