# ROI 검출·추적 및 입력 해상도 비교

프로젝트 루트에서 실행합니다. 기본 보완 모드는 `test2.mp4`와 루트의 `roi_config.json`으로
원본 프레임을 직접 크롭해 분석하고 새 실행 폴더에 결과를 저장합니다.
`--legacy`로 실행하는 경우에는 기존 구역별 `roi_output/{구역}.mp4`도 사용하며,
그 JSON과 분할 영상은 같은 선택·추출 작업에서 만든 파일이어야 합니다.

검출·추적용 추가 패키지는 `pip install -r requirements-tracking.txt`로 설치합니다.

짧은 누락의 예측 표시, ID 재연결, 구역 소속 안정화, 실제 출입선 지정과 별도 비교 저장은
[공간 추적 안내](TRACKING.md)를 참고하세요. 기존 결과를 보존하는 실행은 다음과 같습니다.

```powershell
python ROI_selecter/roi_yolo_merge.py --enhanced --no-preview
```

## 확대 배율과 모델 입력 해상도

보완 모드는 `tracking_config.json`, 기존 모드는 `roi_yolo_merge.py`에서 두 값을 독립적으로 지정합니다.

```python
REGION_SCALE = {
    "football": 2.0,
    "track": 2.0,
    "basketball": 2.0,
}
REGION_IMGSZ = {
    "football": 2560,
    "track": 1536,
    "basketball": 960,
}
```

- `REGION_SCALE`: OpenCV로 크롭 이미지를 확대하는 배율. 확대 화면·저장 영상 크기도 이 값에 따라 결정됩니다.
- `REGION_IMGSZ`: YOLO가 실제 분석할 입력 크기. 32의 배수로 지정하며 영상 비율은 유지합니다.
- 등록되지 않은 구역은 `SCALE`, `IMGSZ`를 기본값으로 사용합니다.
- 두 설정은 독립적입니다. 배율을 높여도 `imgsz`가 같으면 모델 입력의 사람 크기가 그만큼 커지는 것은 아닙니다.
- 현재 해상도 값은 초기 설정입니다. 정답 인원·박스와 평가한 최적값은 아닙니다.

## 검출·추적 실행

사람(`person`, COCO class 0)과 공(`sports ball`, class 32)을 한 번에 검출합니다.
`CONF=0.15`는 사람, `BALL_CONF=0.25`는 공의 신뢰도 기준입니다.
`BALL_CONF=None`으로 설정하면 공 검출을 끌 수 있습니다.
사람은 구역별 색상과 ID로, 공은 노란 박스·원과 `Ball` 라벨로 표시합니다.
사람은 발 위치, 공은 박스 중심이 ROI 안에 있는지 검사합니다.
중복 검출은 객체 종류별로 제거하므로 사람이 공을 가리거나 박스가 겹쳐도 서로 제거하지 않습니다.
사람만 ByteTrack으로 추적하며 공에는 사람 ID를 붙이지 않습니다.

```powershell
python ROI_selecter/roi_yolo_merge.py --legacy
```

원본 위 검출 결과와 구역별 확대 화면을 표시합니다. `Esc`로 종료합니다.
창 없이 저장하거나 짧게 실행하려면 다음과 같이 실행합니다.

```powershell
python ROI_selecter/roi_yolo_merge.py --legacy --no-preview --max-frames 120
```

결과:

- `combined_detection.mp4`: 원본 영상 위 검출·ID 표시
- `outputs/roi_analysis/*_enlarged.mp4`: 구역별 확대 영상 위 검출·ID 표시
- `outputs/roi_analysis/detections.csv`: 프레임 번호, 초, 구역, 객체 종류, 추적 ID, 신뢰도, 원본 좌표 박스·중심·발 위치, 확대 배율, 모델 입력 크기
- `outputs/roi_analysis/summary.json`: 설정과 사람 처리·추적 지표(`metrics`), 공 검출 지표(`ball_metrics`)

공의 CSV 행에는 `class_id=32`, `class_name=sports ball`과 중심 좌표가 기록되며, 사람용 발 위치와 추적 ID는 비워 둡니다.

프레임 번호는 **0부터**, 시각은 원본 프레임 번호 / 원본 FPS입니다. 중간 프레임을 생략하지 않습니다.
기본값은 CPU이며, `ENABLE_TRACKING=False`로 추적을 끌 수 있습니다.
ByteTrack은 병합 후 원본 좌표에서 실행하므로 세 구역이 하나의 ID 공간을 사용합니다.
추적이 확정되지 않은 검출은 CSV의 ID가 비어 있어도 검출 결과에는 남습니다.
가림·재진입·구역 경계에서 같은 사람의 ID 유지가 보장되는 것은 아닙니다.
다시 실행하면 같은 출력 경로의 파일은 덮어씁니다.

## 동일 프레임 및 연속 구간 비교

```powershell
python ROI_selecter/compare_roi_settings.py --start-frame 60 --frames 60 --sample-frame 90 --scales 1 2 --sizes football=960,1920,2560 --sizes track=960,1280,1536 --sizes basketball=960,1280 --save-videos --output outputs/roi_comparison/my_run
```

각 구역에서 모든 `scale × imgsz` 조합을 실행합니다.
원본의 동일한 90번 프레임을 비교 이미지로 만들고, 동일한 60~119번 프레임을 빠짐없이 순서대로 처리합니다.
설정마다 새 추적기를 만들고 모델 워밍업 후 측정합니다. 신뢰도·모델·추적 설정은 동일합니다.
비교는 기본 CPU 스레드 4개이며 `--threads`로 변경합니다. 실제 측정 환경은 JSON에 기록합니다.

출력:

- `{구역}_same_frame_comparison.jpg`: 동일 프레임의 배율·해상도별 비교
- `comparison.csv`, `comparison.json`: 설정별 연속 구간 지표
- `{구역}_scale{배율}_imgsz{해상도}/detections.csv`: 원본 좌표 검출·ID 시계열
- 각 설정 폴더의 `same_frame.jpg`, `metrics.json`
- `--save-videos`를 지정한 경우 `enlarged_tracking.mp4`: 해당 설정의 확대된 추적 영상

비교 시 ID는 **구역·실험 설정마다 별개**입니다. 서로 다른 실험의 같은 숫자 ID가 같은 사람을 의미하지 않습니다.
기존 검출률·추적 지표는 사람만 평가합니다. 공의 표본 개수(`sample_balls`), 평균 개수(`mean_balls_per_frame`),
검출 프레임 비율(`ball_detected_frame_ratio`)은 별도로 기록하며 사람 수나 추적 지표에 더하지 않습니다.

## 지표 해석

| 지표 | 의미 |
|---|---|
| `mean_detections_per_frame` | 프레임당 평균 검출 박스 수. 실제 정답 인원수나 정확도가 아님 |
| `detected_frame_ratio` | 하나 이상 검출된 프레임 비율. 실제 검출률(recall)이 아님 |
| `processing_fps` | 디코딩·OpenCV 확대·모델 추론·좌표 환산·추적 처리 FPS |
| `inference_fps` | YOLO 호출 시간만으로 계산한 FPS |
| `end_to_end_fps` | 지표 계산·CSV 및 선택적 영상 저장까지 포함한 비교 실행 FPS |
| `tracked_detection_ratio` | 검출 중 추적 ID가 붙은 비율 |
| `mean_track_observations` | ID당 관측 프레임 수. 긴 영상·검출 수에도 영향을 받음 |
| `track_reappearance_gaps` | 같은 ID의 관측이 끊겼다가 다시 등장한 횟수. ID 변경 자체는 측정하지 않음 |
| `adjacent_iou_id_consistency` | 인접 프레임 박스를 IoU 0.3 이상으로 대응했을 때 ID 일치 비율. 밀집·교차 이동에서 부정확할 수 있는 참고 지표 |
| `precision`, `recall` | 정답 박스가 있는 프레임에서만 계산. 정답 없으면 `null` |
| `gt_id_switches_consecutive_frames` | 같은 정답 ID가 연속 프레임에서 대응된 추적 ID를 바꾼 횟수. 대응 비교가 없으면 `null` |

처리 FPS에는 비교 이미지 생성·CSV·영상 인코딩이 포함되지 않습니다. 전체 저장 비용은 `end_to_end_fps`로 비교합니다.
비교 실행에서는 워밍업을 제외합니다. 일반 실행의 `summary.json`은 워밍업이 포함된 처리 통계입니다.
농구장에 사람이 없는 구간만으로는 농구장의 최적 검출 해상도를 판단할 수 없습니다.

## 정답 데이터로 실제 검출률 측정

`--labels`에 다음 형태의 JSON을 전달할 수 있습니다. 아래 좌표는 **형식 설명용 예시이며 실제 정답이 아닙니다.**

```json
{
  "coordinate_system": "original_video_pixels",
  "frames": {
    "90": [{"id": "player1", "bbox": [100, 200, 120, 250]}],
    "91": [{"id": "player1", "bbox": [102, 200, 122, 250]}]
  }
}
```

`bbox`는 원본 영상의 `[x1, y1, x2, y2]`입니다. 같은 사람은 프레임이 달라도 같은 정답 `id`를 사용합니다.
`[]`는 해당 프레임에 사람이 없다고 정답 표시한 것이며, 키가 없는 프레임은 평가에서 제외합니다.
각 구역의 발 위치 기준으로 정답도 동일하게 필터링합니다.
IoU 0.5 이상인 박스를 IoU가 높은 순으로 일대일 대응해 precision/recall을 계산합니다.
이 간이 평가는 COCO mAP 또는 표준 MOT 평가와 같지 않습니다.
검출 수만으로 최적 해상도를 자동 확정하지 않고, 정답·오검출·추적 지표·FPS를 함께 보고 선택합니다.

## 원본 좌표와 향후 분석

YOLO 결과는 이미 YOLO 내부 리사이즈를 되돌린 입력 이미지 좌표입니다.
코드는 OpenCV의 실제 가로·세로 확대율을 각각 되돌린 후 크롭 시작 위치를 더합니다.

```text
원본 x = 검출 x / 실제 가로 확대율 + 크롭 시작 x
원본 y = 검출 y / 실제 세로 확대율 + 크롭 시작 y
```

따라서 확대 배율과 모델 입력 크기를 바꿔도 CSV는 같은 원본 픽셀 좌표계를 유지합니다.
확대 영상·시간·ID·위치는 행동 분석과 이동 경로 분석의 입력으로 활용할 수 있습니다.
미터 좌표 변환과 위에서 본 위치 지도는 아래 호모그래피 도구로 생성합니다.
행동 분류와 속도 계산은 아직 구현하지 않았습니다.

## 축구장 호모그래피와 위에서 본 사람 위치

`pitch_homography.py`는 기존 검출 CSV를 읽습니다. YOLO를 다시 실행하지 않습니다.
기본 입력은 `test2.mp4`와 `outputs/roi_analysis/detections.csv`이며, 경기장 크기는
**길이 105m × 폭 68m**입니다. CSV의 `foot_x`, `foot_y`는 해당 원본 영상의 픽셀 좌표여야 합니다.
ROI 크롭 영상이나 확대된 미리보기의 좌표를 직접 넣지 마세요.

### 처음 실행: 네 모서리 선택

프로젝트 루트에서, `requirements-tracking.txt`가 설치된 Python으로 실행합니다.
마우스 선택 창은 데스크톱용 `opencv-python`이 필요합니다.
프로젝트 기본 환경의 `opencv-python-headless`에서는 저장한 기준점을 이용한
`--no-preview` 변환만 가능합니다. 두 OpenCV 배포판은 같은 환경에 함께 설치하지 마세요.

```powershell
python ROI_selecter/pitch_homography.py
```

원본 프레임에서 **축구장 경계선의 네 모서리**를 다음 순서로 클릭합니다.
트랙 바깥 모서리나 단순히 ROI를 감싸는 사각형을 선택하는 것이 아닙니다.
**실제 코너가 화면 밖이면 화면 끝을 코너 대신 클릭하지 말고 아래 `--select-lines`를 사용하세요.**

| 순서 | 클릭 위치 | 지도 좌표 `(x_meter, y_meter)` |
|---|---|---|
| 1 | 화면에서 먼 쪽 왼쪽 (`far-left`) | `(0, 0)` |
| 2 | 먼 쪽 오른쪽 (`far-right`) | `(0, 68)` |
| 3 | 가까운 쪽 오른쪽 (`near-right`) | `(105, 68)` |
| 4 | 가까운 쪽 왼쪽 (`near-left`) | `(105, 0)` |

test2는 먼 쪽·가까운 쪽 변이 **골라인(폭 68m)**이고, 두 골대 사이가 **길이 105m**입니다.
따라서 x는 원본의 먼 쪽 → 가까운 쪽으로, y는 원본의 왼쪽 → 오른쪽으로 증가합니다.
지도는 길이 방향이 가로가 되도록 회전해 표시합니다. 지도 원점은 좌상단이며
오른쪽으로 x가, 아래쪽으로 y가 증가합니다.

- **S / Enter**: 네 점을 검증하고 저장·변환합니다.
- **Z / 마우스 오른쪽 버튼**: 마지막 점을 취소합니다.
- **R**: 선택을 초기화합니다.
- **Esc / 창 닫기**: 기준점을 저장하지 않고 취소합니다.

선택 창은 화면에 맞게 축소하지만, JSON에는 **원본 해상도의 좌표**를 저장합니다.
교차한 사각형, 중복점, 일직선 점, 반대 순서는 저장하지 않습니다.
저장 후 위치 지도 영상이 반복 재생됩니다. **Space**로 일시정지하고 **Esc**로 닫습니다.

### 모서리가 화면 밖이거나 가려진 경우: 경계선 교점으로 보정

```powershell
python ROI_selecter/pitch_homography.py --select-lines
```

다음 네 개의 **흰 경기장 경계선**마다 보이는 점을 두 개씩, 총 8개 클릭합니다.
같은 선의 두 점은 가능한 한 멀리 떨어뜨립니다.

1. 먼 쪽 골라인의 두 점
2. 오른쪽 터치라인의 두 점
3. 가까운 쪽 골라인의 두 점
4. 왼쪽 터치라인의 두 점

**S / Enter**를 누르면 네 직선의 교점으로 경기장 코너를 계산합니다.
이 모드에서는 계산된 코너가 프레임 밖이어도 저장할 수 있으며, 기준으로 사용한
화면 안의 점들도 `boundary_lines_px`에 함께 저장·검증합니다. 트랙 차선, 펜스,
페널티 박스 선을 경기장 외곽선 대신 선택하지 마세요.

현재 test2 기준점은 0번 프레임의 보이는 흰 외곽선 여러 점을 직선으로 맞춰 보정했습니다.
가까운 왼쪽 코너는 약 `(-121, 600)`픽셀로 추정되며, 화면 끝 `x=0`으로 잘라 쓰지 않습니다.
농구장은 붉은 바닥 전체가 아닌 흰 코트 외곽선으로, 나무에 가려진 코너는 선의 교점으로
추정했습니다. 트랙은 실제 바닥을 따라 여러 다각형으로 나눴습니다.
이 값들은 영상에서 관측·추정한 경계이며 현장 실측값은 아닙니다.

`roi_yolo_merge.py`는 각 다각형의 원본 프레임 영역에 48픽셀의 여유를 두어 별도로 분석한 후,
발 위치가 해당 지면 ROI 안에 있는 검출을 원본 좌표에서 중복 제거·추적합니다.
넓은 트랙 전체를 한 번에 축소하거나, 경계선 부근 사람의 상체를 지면 마스크로 지워서
사람을 놓치는 현상을 줄이기 위한 처리입니다. 미리보기·저장 영상은 구역 전체 화면을 유지합니다.
기존 `--legacy` 경로는 ROI JSON을 바꾸면 해당 위치로 ROI 영상도 다시 추출해야 합니다.
기본 보완 모드는 JSON으로 원본 프레임을 직접 분석하므로 기존 ROI MP4를 사용하지 않습니다.

### 저장·재사용 및 다시 선택

기준점과 변환 행렬, 영상 해상도·SHA-256, 선택 프레임, 경기장 치수는
루트의 `pitch_calibration.json`에 저장됩니다. 이후에는 자동으로 재사용합니다.
다른 영상의 기준점을 잘못 쓰지 않도록 영상 내용과 해상도가 일치하는지 검사합니다.

```powershell
# 저장한 기준점으로 CSV와 지도만 생성 (선택 창·재생 창 없음)
python ROI_selecter/pitch_homography.py --no-preview

# 네 모서리를 다시 지정
python ROI_selecter/pitch_homography.py --select-corners

# 원본 90번 프레임에서 기준점만 지정하고 종료
python ROI_selecter/pitch_homography.py --select-corners --calibration-frame 90 --calibrate-only

# 파일 경로를 명시해서 실행
python ROI_selecter/pitch_homography.py --video test2.mp4 --csv outputs/roi_analysis/detections.csv --calibration pitch_calibration.json --output-dir outputs/pitch_map --no-preview
```

`--length`, `--width`는 **새로 선택하는 기준점**의 치수만 변경합니다.
저장한 기준점을 불러올 때는 JSON에 저장된 치수를 사용합니다.

### 출력과 해석

| 출력 | 내용 |
|---|---|
| `outputs/pitch_map/detections_meters.csv` | 모든 기존 행·열을 보존하고 `x_meter`, `y_meter`, `in_pitch` 추가 |
| `outputs/pitch_map/pitch_map.mp4` | 축구장·트랙·농구장을 같은 미터 좌표계에 표시한 영상 (원본 FPS·프레임 번호 유지) |
| `outputs/pitch_map/pitch_map_last.png` | 분석 구간 마지막 프레임의 지도 |
| `outputs/pitch_map/pitch_map_summary.json` | 입력 경로, 치수, 처리 프레임 수, 변환한 관측 수 |

사람(`class_id=0`)의 발 위치만 변환합니다. 공이나 발 위치가 없는 행의 새 열은 비워 둡니다.
**축구장·트랙·농구장을 같은 평면으로 보고 하나의 호모그래피로 함께 변환합니다.**
축구장 밖의 사람도 미터 좌표와 `in_pitch=0`을 기록하고 **지도에 그대로 표시**합니다.
`in_pitch`는 축구장 안/밖을 설명하는 열이며, 기본 지도에서 사람을 숨기는 조건이 아닙니다.
좌표를 경기장 경계로 잘라 넣지 않습니다. 추적 ID가 있으면 점 옆에 표시합니다.
노랑은 축구장, 주황은 트랙, 파랑은 농구장 ROI이며, 위쪽 범례에 구역별 인원도 표시합니다.
test2에서는 기본적으로 `roi_config.json`의 세 구역 경계도 같은 호모그래피로 변환해 표시합니다.
구역 선택 경계는 실측한 트랙·농구장 전체 경계와 다를 수 있습니다.

지도는 축구장 주위 약 30m와 모든 프레임의 사람 위치를 포함하도록 범위를 정하며,
영상 전체에서 같은 축척과 범위를 유지합니다. 음수 좌표나 `x_meter > 105`인 좌표도 유효합니다.
지평선에 가까운 ROI 꼭짓점 때문에 지도가 지나치게 축소되는 것을 막기 위해, 구역 경계선은
이 표시 범위에서 잘라 그립니다. 사람 위치는 모두 표시 범위에 포함합니다.
다른 구역 설정 파일은 `--regions 경로.json`으로 지정할 수 있습니다.
요약 JSON에 지도 범위(`map_bounds_m`)와 변환된 구역 경계(`regions_meters`)도 저장합니다.

```powershell
# 같은 축구장 기준점으로 세 구역을 함께 변환·저장
python ROI_selecter/pitch_homography.py --no-preview

# 축구장 안의 사람만 보고 싶은 경우
python ROI_selecter/pitch_homography.py --pitch-only
```

CSV에 객체 종류 열이 없는 이전 형식은 사람 검출 CSV로 취급합니다.

인접한 검출 실행의 `summary.json`이 FPS·해상도·프레임 범위와 일치하면 그 분석 프레임 수를
사용해, 검출이 하나도 없는 중간·마지막 프레임도 유지합니다. summary가 없으면 마지막 CSV
프레임까지 생성합니다. 끝의 빈 프레임을 포함하려면 `--frame-count 67`처럼 분석 프레임 수를
직접 지정할 수 있습니다. 값은 0부터 시작하는 마지막 프레임 번호보다 1 커야 합니다.
요약의 변환 수는 **프레임별 사람 관측 수의 합계**이며 서로 다른 사람 수가 아닙니다.
기존 CSV와 검출 영상은 변경하지 않습니다.

이 변환은 카메라가 고정되어 있고 경기장이 평면이라는 가정에 기반합니다.
105m × 68m는 지정한 기준 치수이며, 실제 경기장 치수가 다르면 좌표의 비율도 달라집니다.
가려진 모서리 추정, 클릭 오차, 렌즈 왜곡, 발 위치 검출 오차가 미터 좌표에 영향을 줍니다.
팬·틸트·줌이나 장면 전환이 있는 영상에는 프레임별 보정이 별도로 필요합니다.
