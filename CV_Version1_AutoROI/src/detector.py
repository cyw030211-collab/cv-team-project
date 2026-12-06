import math

import cv2
import numpy as np


def create_model(settings):
    # A separate model instance per camera keeps tracker state independent.
    from ultralytics import YOLO
    return YOLO(settings['model'])


def enhance_luminance(frame, clahe, gamma_lut=None):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    light = clahe.apply(lab[:,:,0])
    lab[:,:,0] = cv2.LUT(light,gamma_lut) if gamma_lut is not None else light
    return cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)


def make_outside_roi_enhancer(roi, shape, options):
    regions = roi['regions'] if roi else []
    polygons = [r['polygon'] for r in regions if r['name']=='zoom_owned' and r['mode']=='exclude']
    if not polygons:
        return None
    clip = options.get('clip_limit',2.0)
    tiles = options.get('tile_grid_size',8)
    gamma = options.get('gamma',1.0)
    if not math.isfinite(clip) or clip<=0 or not math.isfinite(gamma) or gamma<=0:
        raise ValueError('outside_roi_contrast: clip_limit and gamma must be finite and positive')
    if type(tiles) is not int or not 1<=tiles<=min(shape[:2]):
        raise ValueError('outside_roi_contrast: tile_grid_size must be a positive tile count within frame dimensions')
    mask = np.full(shape[:2],255,np.uint8)
    for polygon in polygons:
        pts = np.asarray(polygon,dtype=float)
        if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<3 or not np.isfinite(pts).all():
            raise ValueError('Invalid zoom_owned polygon for outside_roi_contrast')
        cv2.fillPoly(mask,[np.rint(pts).astype(np.int32)],0)
    clahe = cv2.createCLAHE(clipLimit=clip,tileGridSize=(tiles,tiles))
    lut = np.rint(255*(np.arange(256)/255)**gamma).astype(np.uint8) if gamma!=1 else None

    def enhance(frame):
        return cv2.copyTo(enhance_luminance(frame,clahe,lut),mask,frame.copy())

    return enhance


def track_frame(model, frame, settings, outside_enhancer=None):
    if outside_enhancer is not None:
        frame = outside_enhancer(frame)
    elif settings.get('clahe'):
        frame = enhance_luminance(frame,cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)))
    kwargs = dict(persist=True, classes=[0], imgsz=settings['imgsz'],
                  conf=settings['conf'], iou=settings['iou'],
                  tracker=settings['tracker'], verbose=False)
    if settings.get('quantize') is not None:
        kwargs['quantize'] = settings['quantize']  # 16 = FP16 on CUDA; ignored as FP32 on CPU
    if settings.get('device') is not None:
        kwargs['device'] = settings['device']
    return model.track(frame, **kwargs)[0]
