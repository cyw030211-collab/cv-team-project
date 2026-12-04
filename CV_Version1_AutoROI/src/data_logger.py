import csv
import json

FIELDS = ['frame_id','timestamp','sync_timestamp','camera_id','track_id','local_key','class_id','confidence','x1','y1','x2','y2','foot_x','foot_y','bbox_width','bbox_height','region_id','is_overlap','is_kept']
STATS = ['frame_id','timestamp','sync_timestamp','detections','tracked','kept','mean_confidence']


def csv_writer(file, fields=FIELDS):
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    return writer


def save_json(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
