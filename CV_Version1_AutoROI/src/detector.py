from ultralytics import YOLO
import cv2


def create_model(settings):
    # A separate model instance per camera keeps tracker state independent.
    return YOLO(settings['model'])


def track_frame(model, frame, settings):
    if settings.get('clahe'):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:,:,0] = cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(lab[:,:,0])
        frame = cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
    kwargs = dict(persist=True, classes=[0], imgsz=settings['imgsz'],
                  conf=settings['conf'], iou=settings['iou'],
                  tracker=settings['tracker'], verbose=False)
    if settings.get('device') is not None:
        kwargs['device'] = settings['device']
    return model.track(frame, **kwargs)[0]
