"""Compatibility imports and entry point for world calibration."""
import json
from pathlib import Path

from auto_roi import project

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output/map'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')


if __name__=='__main__':
    from calibration import main
    main()
