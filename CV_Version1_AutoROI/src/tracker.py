
def extract_tracks(result, frame_id, timestamp, camera, offset):
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []
    rows = []
    for bbox, tid, conf, cls in zip(boxes.xyxy.cpu().tolist(), boxes.id.int().cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.int().cpu().tolist()):
        x1,y1,x2,y2 = bbox
        rows.append(dict(frame_id=frame_id,timestamp=timestamp,sync_timestamp=timestamp+offset,
                         camera_id=camera,track_id=tid,local_key=f'{camera}_{tid}',class_id=cls,
                         confidence=conf,x1=x1,y1=y1,x2=x2,y2=y2,
                         foot_x=(x1+x2)/2,foot_y=y2,bbox_width=x2-x1,bbox_height=y2-y1))
    return rows
