import cv2
import numpy as np

from roi_filter import classify


class OcclusionOverlay:
    """Estimate boxes for display during short gaps behind the near fence."""

    def __init__(self, path, shape, fence):
        background = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if background is None or background.shape != shape:
            raise ValueError(f'Background must match the video dimensions: {path}')
        self.background = cv2.GaussianBlur(background, (9, 9), 3)
        self.fence = np.asarray(fence, dtype=np.float32) * [shape[1], shape[0]]
        self.fence = self.fence.astype(np.float32)
        self.observations = {}
        self.kernel = np.ones((3, 3), np.uint8)

    def draw_rows(self, frame, rows, selected, roi, timestamp):
        visible = {row['track_id'] for row in rows}
        for row in rows:
            tid = row['track_id']
            if row['is_kept']:
                previous = self.observations.get(tid)
                self.observations[tid] = (timestamp, row, previous[:2] if previous else None)
            else:
                self.observations.pop(tid, None)

        display = list(selected)
        occupied = np.array([[r[k] for k in ('x1', 'y1', 'x2', 'y2')] for r in rows],
                            dtype=float).reshape(-1, 4)
        for tid, (last_time, row, previous) in list(self.observations.items()):
            gap = timestamp - last_time
            if gap > .25:
                del self.observations[tid]
            if tid in visible or gap > .25 or previous is None:
                continue
            box = np.array([row[k] for k in ('x1', 'y1', 'x2', 'y2')], dtype=float)
            size = box[2:] - box[:2]
            if np.any(size <= 0):
                continue
            prior_time, prior_row = previous
            dt = last_time - prior_time
            if not 0 < dt <= .25:
                continue
            motion = np.array([row[k] - prior_row[k] for k in ('foot_x', 'foot_y')])
            box += np.tile(np.clip(motion * gap / dt, -size * .75, size * .75), 2)
            center = (box[:2] + box[2:]) / 2
            if cv2.pointPolygonTest(self.fence, tuple(center), True) < -size[1] / 2:
                continue
            box += np.tile(self.foreground_shift(frame, box, size), 2)
            box = np.clip(box, 0, [frame.shape[1] - 1, frame.shape[0] - 1] * 2)
            if np.any(box[2:] <= box[:2]):
                continue
            intersection = np.maximum(0, np.minimum(occupied[:, 2:], box[2:])
                                      - np.maximum(occupied[:, :2], box[:2]))
            if np.any(np.prod(intersection, axis=1) > .5 * np.prod(box[2:] - box[:2])):
                continue
            x1, y1, x2, y2 = box
            foot_x = (x1 + x2) / 2
            region, overlap, keep = classify((foot_x, y2), roi)
            if keep:
                display.append(dict(row, x1=x1, y1=y1, x2=x2, y2=y2, foot_x=foot_x,
                                    foot_y=y2, region_id=region, is_overlap=int(overlap),
                                    occlusion_estimate=True))
        return display

    def foreground_shift(self, frame, box, size):
        margin = np.tile(size * .2, 2) * [-1, -1, 1, 1]
        bounds = np.rint(box + margin).astype(int)
        x1, y1, x2, y2 = np.clip(bounds, 0, [frame.shape[1], frame.shape[0]] * 2)
        if x2 - x1 < 5 or y2 - y1 < 5:
            return (0, 0)
        # Include the Gaussian kernel radius so the patch aligns with the blurred reference.
        left, top = max(0, x1 - 4), max(0, y1 - 4)
        patch = frame[top:y2 + 4, left:x2 + 4]
        blurred = cv2.GaussianBlur(patch, (9, 9), 3)
        blurred = blurred[y1 - top:y2 - top, x1 - left:x2 - left]
        diff = cv2.absdiff(blurred, self.background[y1:y2, x1:x2]).astype(np.float32)
        mask = (np.sum(diff * diff, axis=2) > 50 ** 2).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        center = (box[:2] + box[2:]) / 2
        shifts = centers[1:count] + [x1, y1] - center
        distances = np.linalg.norm(shifts / size, axis=1)
        areas = stats[1:count, cv2.CC_STAT_AREA]
        candidates = np.flatnonzero((areas >= max(6, .03 * np.prod(size)))
                                    & (areas <= .8 * np.prod(size)) & (distances < .55))
        if candidates.size:
            nearest = candidates[np.argmin(distances[candidates])]
            return np.clip(shifts[nearest], -size * .2, size * .2)
        return (0, 0)
