from pathlib import Path

import cv2


def save_png(path: Path, image):
    """Encode with OpenCV and let pathlib handle Unicode paths."""
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise IOError(f'PNG encoding failed: {path}')
    path.write_bytes(encoded.tobytes())
