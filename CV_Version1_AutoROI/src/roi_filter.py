import cv2
import numpy as np


def classify(point, roi):
    """Return region, overlap, keep. Exclusion wins except explicit overlap."""
    if roi is None:
        return 'soccer', False, True
    hits = [r for r in roi['regions'] if cv2.pointPolygonTest(
        np.asarray(r['polygon'], dtype=np.float32), tuple(map(float, point)), False) >= 0]
    for mode in ('overlap', 'exclude', 'include'):
        for r in hits:
            if r['mode'] == mode:
                return r['name'], mode == 'overlap', mode != 'exclude'
    return 'outside', False, not any(r['mode'] == 'include' for r in roi['regions'])


def draw_regions(frame, roi):
    if roi is None:
        return frame
    overlay = frame.copy()
    colors = {'include': (30, 180, 30), 'exclude': (0, 0, 230), 'overlap': (0, 200, 255)}
    for r in roi['regions']:
        pts = np.rint(np.asarray(r['polygon'], dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(overlay, [pts], colors[r['mode']])
    cv2.addWeighted(overlay, .16, frame, .84, 0, frame)
    for r in roi['regions']:
        pts = np.rint(np.asarray(r['polygon'], dtype=np.float64)).astype(np.int32)
        color = colors[r['mode']]
        cv2.polylines(frame, [pts], True, color, 2)
        cv2.putText(frame, r['name'], tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
    return frame
