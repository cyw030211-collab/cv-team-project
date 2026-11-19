# ROI 검출·추적 및 입력 해상도 비교

프로젝트 루트에서 실행합니다. 기존 `roi_selector.py`의 다각형 마스크·크롭 방식과 구역별 MP4는 그대로 사용합니다.
현재 입력은 `test2.mp4`, 루트의 `roi_config.json`, `roi_output/{구역}.mp4`입니다.
JSON과 분할 영상은 같은 선택·추출 작업에서 만든 파일이어야 합니다.

검출·추적용 추가 패키지는 `pip install -r requirements-tracking.txt`로 설치합니다.

## 확대 배율과 모델 입력 해상도

`roi_yolo_merge.py`에서 두 값을 독립적으로 지정합니다.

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
python ROI_selecter/roi_yolo_merge.py
```

원본 위 검출 결과와 구역별 확대 화면을 표시합니다. `Esc`로 종료합니다.
창 없이 저장하거나 짧게 실행하려면 다음과 같이 실행합니다.

```powershell
python ROI_selecter/roi_yolo_merge.py --no-preview --max-frames 120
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
행동 분류, 실제 미터 단위 거리·속도 계산은 아직 구현하지 않았습니다.
실제 거리·속도에는 운동장 기준점과 실측 치수를 이용한 좌표 보정(예: 호모그래피)이 추가로 필요합니다.
