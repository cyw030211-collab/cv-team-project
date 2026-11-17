import cv2 as cv
import numpy as np
import json
from pathlib import Path

# ==========================================
# 1. 설정
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = PROJECT_ROOT / "data" / "test2.mp4"
JSON_PATH = "roi_config.json"
OUTPUT_DIR = Path("roi_output")

# 각 구역의 이름과 표시 색상 (BGR)
REGIONS = {
    "1": ("football", (0, 255, 0)),
    "2": ("track", (0, 165, 255)),
    "3": ("basketball", (255, 100, 0))
}

DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 800

# ==========================================
# 2. 전역 변수
# ==========================================
regions = {
    name: [] for name, _ in REGIONS.values()
}
current_key = "1"
current_points = []
scale = 1.0
first_frame = None

# ==========================================
# 3. 마우스 클릭 이벤트
# ==========================================
def mouse_callback(event, x, y, flags, param):
    global current_points

    if event == cv.EVENT_LBUTTONDOWN:
        # 화면 표시 좌표 -> 원본 픽셀 좌표
        px = int(round(x / scale))
        py = int(round(y / scale))

        h, w = first_frame.shape[:2]
        px = np.clip(px, 0, w - 1)
        py = np.clip(py, 0, h - 1)

        current_points.append([int(px), int(py)])

        print(f"Point: ({px}, {py})")


# ==========================================
# 4. ROI 미리보기 그리기
# ==========================================
def draw_regions(frame):
    overlay = frame.copy()
    display = frame.copy()

    # 확정된 다각형
    for key, (name, color) in REGIONS.items():
        for polygon in regions[name]:
            pts = np.array(polygon, dtype=np.int32)

            cv.fillPoly(overlay, [pts], color)

            cv.polylines(
                display, [pts], True, color, 3
            )

            center = np.mean(pts, axis=0).astype(int)
            cv.putText(
                display, name,
                tuple(center),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8, color, 2
            )

    # 투명하게 색상 합성
    display = cv.addWeighted(
        overlay, 0.2, display, 0.8, 0
    )

    # 현재 선택 중인 점
    if current_points:
        name, color = REGIONS[current_key]
        pts = np.array(current_points, dtype=np.int32)

        for i, (x, y) in enumerate(current_points):
            cv.circle(display, (x, y), 6, color, -1)

            cv.putText(
                display, str(i + 1),
                (x + 7, y - 7),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2
            )

        if len(pts) >= 2:
            cv.polylines(
                display, [pts], False, color, 2
            )

    return display


# ==========================================
# 5. ROI 설정 저장
# ==========================================
def save_config():
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(regions, f, indent=2, ensure_ascii=False)

    print("ROI 저장 완료:", JSON_PATH)


# ==========================================
# 6. ROI 마스크 생성
# ==========================================
def build_mask(frame_shape, polygons):
    h, w = frame_shape[:2]

    mask = np.zeros((h, w), dtype=np.uint8)

    for polygon in polygons:
        pts = np.array(polygon, dtype=np.int32)
        cv.fillPoly(mask, [pts], 255)

    return mask


# ==========================================
# 7. ROI 영상 추출
# ==========================================
def export_roi_videos():
    OUTPUT_DIR.mkdir(exist_ok=True)

    cap = cv.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError("원본 영상 열기 실패")

    fps = cap.get(cv.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))

    writers = {}
    roi_infos = {}

    for name, polygons in regions.items():
        if not polygons:
            continue

        # 해당 구역 전체의 마스크
        mask = build_mask((h, w), polygons)

        # 다각형을 감싸는 직사각형 좌표
        all_pts = np.array(
            [p for poly in polygons for p in poly],
            dtype=np.int32
        )

        x, y, rw, rh = cv.boundingRect(all_pts)

        # 영상 좌표 범위 보정
        x = max(0, x)
        y = max(0, y)
        rw = min(rw, w - x)
        rh = min(rh, h - y)

        if rw <= 0 or rh <= 0:
            continue

        # MP4 코덱은 짝수 크기가 안전함
        output_w = rw + (rw % 2)
        output_h = rh + (rh % 2)

        writer = cv.VideoWriter(
            str(OUTPUT_DIR / f"{name}.mp4"),
            cv.VideoWriter_fourcc(*"mp4v"),
            fps,
            (output_w, output_h)
        )

        if not writer.isOpened():
            raise RuntimeError(f"{name} 영상 저장 실패")

        writers[name] = writer

        roi_infos[name] = {
            "rect": (x, y, rw, rh),
            "size": (output_w, output_h),
            "mask": mask[y:y+rh, x:x+rw]
        }

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            for name, info in roi_infos.items():
                x, y, rw, rh = info["rect"]
                output_w, output_h = info["size"]

                # 원본 프레임에서 직사각형 Crop
                crop = frame[y:y+rh, x:x+rw]

                # 다각형 바깥을 검은색으로 처리
                masked = cv.bitwise_and(
                    crop, crop, mask=info["mask"]
                )

                output = np.zeros(
                    (output_h, output_w, 3),
                    dtype=np.uint8
                )
                output[:rh, :rw] = masked

                writers[name].write(output)

    finally:
        cap.release()
        for writer in writers.values():
            writer.release()

    print("ROI 영상 추출 완료:", OUTPUT_DIR)


# ==========================================
# 8. 메인 프로그램
# ==========================================
def main():
    global first_frame, scale, current_key
    global current_points, regions

    cap = cv.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError("영상 파일을 열 수 없습니다.")

    ret, first_frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError("첫 프레임 읽기 실패")

    h, w = first_frame.shape[:2]

    scale = min(
        DISPLAY_MAX_WIDTH / w,
        DISPLAY_MAX_HEIGHT / h,
        1.0
    )

    window_name = "ROI Selector"

    cv.namedWindow(window_name)
    cv.setMouseCallback(window_name, mouse_callback)

    print("\n===== ROI 선택 방법 =====")
    print("1 : 축구장 선택")
    print("2 : 트랙 선택")
    print("3 : 농구장 선택")
    print("마우스 좌클릭 : 꼭짓점 추가")
    print("Enter : 현재 다각형 확정")
    print("Z : 마지막 점 취소")
    print("C : 현재 선택 중인 점 초기화")
    print("S : ROI 저장 및 영상 추출")
    print("Q 또는 ESC : 종료")
    print("========================\n")

    while True:
        display = draw_regions(first_frame)

        name, color = REGIONS[current_key]

        # 좌상단에 현재 선택 구역 표시
        cv.rectangle(
            display, (0, 0), (500, 60),
            (0, 0, 0), -1
        )

        cv.putText(
            display, f"SELECTING: {name}",
            (15, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            1, color, 2
        )

        view = cv.resize(
            display,
            None,
            fx=scale,
            fy=scale
        )

        cv.imshow(window_name, view)

        key = cv.waitKey(20) & 0xFF

        # 구역 변경
        if key in (ord("1"), ord("2"), ord("3")):
            if current_points:
                print("선택 중인 다각형이 초기화됩니다.")
                current_points = []

            current_key = chr(key)
            print("선택 구역:", REGIONS[current_key][0])

        # 다각형 확정
        elif key in (13, 10):
            if len(current_points) >= 3:
                name, _ = REGIONS[current_key]

                regions[name].append(current_points.copy())
                current_points = []

                print(f"{name} ROI 확정!")
            else:
                print("최소 3개의 점이 필요합니다.")

        # 마지막 점 취소
        elif key in (ord("z"), ord("Z")):
            if current_points:
                current_points.pop()

        # 현재 점 초기화
        elif key in (ord("c"), ord("C")):
            current_points = []

        # 저장 및 추출
        elif key in (ord("s"), ord("S")):
            if current_points:
                print("Enter로 다각형을 먼저 확정하세요.")
                continue

            save_config()
            export_roi_videos()
            break

        # 종료
        elif key in (ord("q"), ord("Q"), 27):
            break

    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
