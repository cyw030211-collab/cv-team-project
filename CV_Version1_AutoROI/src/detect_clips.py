"""Detection-only clips for videos from other sites (no AutoROI, no map).

Runs the same detector and tracker settings as main.py on each video and keeps
only the annotated MP4. Used for the night-time comparison videos:

    python src/detect_clips.py input/wide1.mp4 input/zoom1.mp4 ...

A file name starting with "wide" uses the Wide detector settings (larger input
size), otherwise the Zoom settings. No ROI is applied, so every detection in the
frame is drawn, and the fence occlusion overlay is off because it would add
estimated boxes the model did not produce.
"""
import argparse
import json
import math
import shutil
from pathlib import Path

from main import ROOT, process


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('videos', nargs='+', type=Path)
    p.add_argument('--output-dir', type=Path, default=ROOT / 'output/dark')
    p.add_argument('--start', type=float, default=0., help='Start time in seconds')
    p.add_argument('--duration', type=float, default=10., help='Clip length in seconds')
    p.add_argument('--clahe', action='store_true', help='Apply luminance CLAHE to the whole frame')
    a = p.parse_args()
    if not all(math.isfinite(v) for v in (a.start, a.duration)) or a.start < 0 or a.duration <= 0:
        p.error('--start must be >= 0 and --duration > 0')
    base = json.loads((ROOT / 'config/settings.json').read_text(encoding='utf-8'))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for video in a.videos:
        video = video if video.is_absolute() else ROOT / video
        if not video.is_file():
            p.error(f'{video} not found')
        camera = 'wide' if video.stem.lower().startswith('wide') else 'zoom'
        settings = json.loads(json.dumps(base))
        cfg = settings['cameras'][camera]
        cfg['video'] = str(video.relative_to(ROOT))
        cfg.pop('background', None)  # no fence overlay at another site
        settings.update(tracker=str(ROOT / settings['tracker']), clahe=a.clahe,
                        detect_fps=None, detected_video_scale=1.0)  # every frame, full size
        import cv2
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        work = a.output_dir / f'_work_{video.stem}'
        process(camera, settings, limit=round(a.duration * fps), output_root=work,
                start_seconds=a.start, use_roi=False)
        target = a.output_dir / f'{video.stem}_detected.mp4'
        shutil.move(str(work / camera / f'{camera}_detected.mp4'), str(target))
        shutil.rmtree(work)
        print(f'Saved {target}')


if __name__ == '__main__':
    main()
