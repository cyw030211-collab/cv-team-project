import os
from pathlib import Path

import cv2
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = PROJECT_ROOT / "data" / "test2.mp4"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "yolo11n.pt"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "detect" / "person-test"
INFERENCE_SIZE = 1280
PERSON_CONFIDENCE = 0.15


def test_yolo_detects_people_in_local_video() -> None:
    pytest.importorskip("ultralytics", reason="Install ultralytics to run the YOLO video test")

    if not VIDEO_PATH.is_file():
        pytest.skip(f"Video not found: {VIDEO_PATH}")

    model_path = Path(os.environ.get("YOLO_MODEL", str(DEFAULT_MODEL_PATH))).expanduser()
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.is_file():
        pytest.skip(
            f"Local YOLO weights not found: {model_path} (set YOLO_MODEL to a weights file)"
        )

    import torch
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    person_class_ids = [
        class_id for class_id, class_name in model.names.items() if class_name.lower() == "person"
    ]
    assert person_class_ids, "The selected YOLO model does not have a 'person' class"

    results = model.predict(
        source=str(VIDEO_PATH),
        device=0 if torch.cuda.is_available() else "cpu",
        classes=person_class_ids,
        imgsz=INFERENCE_SIZE,
        conf=PERSON_CONFIDENCE,
        save=True,
        project=str(OUTPUT_DIR.parent),
        name=OUTPUT_DIR.name,
        exist_ok=True,
        verbose=False,
    )

    assert results, "YOLO did not return any video frame predictions"
    assert any(result.boxes is not None and len(result.boxes) for result in results), (
        "YOLO did not detect any people in the video"
    )
    output_path = OUTPUT_DIR / f"{VIDEO_PATH.stem}.avi"
    assert output_path.is_file(), f"Annotated video was not saved: {output_path}"


def show_video() -> None:
    import cv2
    import torch
    from ultralytics import YOLO

    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    model_path = Path(os.environ.get("YOLO_MODEL", str(DEFAULT_MODEL_PATH))).expanduser()
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {model_path}")

    model = YOLO(str(model_path))
    person_class_ids = [
        class_id for class_id, class_name in model.names.items() if class_name.lower() == "person"
    ]
    if not person_class_ids:
        raise ValueError("The selected YOLO model does not have a 'person' class")

    capture = cv2.VideoCapture(str(VIDEO_PATH))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    frame_delay = max(1, round(1000 / fps)) if fps > 0 else 1
    predictions = model.predict(
        source=str(VIDEO_PATH),
        device=0 if torch.cuda.is_available() else "cpu",
        classes=person_class_ids,
        imgsz=INFERENCE_SIZE,
        conf=PERSON_CONFIDENCE,
        stream=True,
        verbose=False,
    )

    window_name = "YOLO Person Detection - Press Esc to close"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window_name, 1280, 720)

    try:
        for result in predictions:
            cv2.imshow(window_name, result.plot())
            if cv2.waitKey(frame_delay) & 0xFF == 27:
                break
    finally:
        predictions.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    show_video()