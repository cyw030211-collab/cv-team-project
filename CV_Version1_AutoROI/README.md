# 운동장 객체 검출 및 추적 — Version 1

Windows / VS Code / Python 3.10~3.12 권장. 프로젝트 루트(`CV_Version1_AutoROI`)에서 터미널 실행.

## 설치
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
활성화가 차단되면 `.venv\Scripts\python.exe`로 python 명령을 대체 가능. GPU 환경(`..\.venv-gpu`)을 쓸 때는 아래 명령의 `python`을 `..\.venv-gpu\Scripts\python.exe`로 바꾼다.
NVIDIA GPU 사용 시 환경에 맞는 CUDA 지원 PyTorch를 별도로 설치해야 할 수 있음.
첫 실행 시 YOLO 가중치 다운로드에 인터넷 필요.

## 입력
input/wide.mp4 및 input/zoom.mp4에 원본 영상을 복사한다.
config/settings.json에서 파일명, 모델, 입력 크기, device를 수정 가능.
device null은 자동 선택, "cpu"는 CPU, 0은 첫 CUDA GPU.

## 전체 실행 순서

~~~powershell
python src/auto_roi.py --wide-start 5 --zoom-start 5
python src/main.py --camera both --wide-start 5 --zoom-start 5
python src/map_main.py --appearance
python src/grid_flow.py
~~~

모든 결과는 `output/` 아래에 저장되고, 다시 실행하면 같은 위치에 덮어쓴다. 여러 실험을 보존하려면 실행 결과를 별도로 복사하거나 `map_main.py --output-dir`를 쓴다.

Wide와 Zoom 영상은 같은 시점에서 시작하도록 맞춰 두었으므로 두 카메라 사이의 시간 offset은 없다(0). AutoROI와 main.py에는 두 카메라에 같은 시작 시간(`--wide-start 5 --zoom-start 5`)을 준다.

| 폴더 | 만드는 단계 | 내용 |
|---|---|---|
| `registration` | auto_roi | 라인 정합, 카메라별 ROI, 기준 프레임 |
| `wide`, `zoom` | main | 검출 영상, 추적 CSV, 메타데이터 |
| `calibration`, `world_tracks`, `merged`, `map`, `diagnostics`, `evaluation` | map_main | 월드 보정, 통합 ID, 최종 맵, 활동 분류, 진단 |
| `dark` | detect_clips | 다른 장소·야간 영상의 검출 결과 영상 |
| `grid_flow` | grid_flow | 그리드 교차, 군집 흐름 |

## 흰색 라인으로 보정 및 ROI 설정
```powershell
python src/auto_roi.py --wide-start 5 --zoom-start 5
```
1. Wide에서 이름에 해당하는 흰색 선을 따라 드래그한다. Zoom에서 같은 실제 선을 선택한다. 두 영상에 공통으로 보이는 길이 방향 2개와 폭 방향 2개 이상이 필요하다. 예를 들어 페널티 박스 양옆 선, 박스 앞선, 중앙선을 사용할 수 있다.
2. N/B로 선 이름을 넘기고, X로 삭제하고, U로 되돌린다. near는 두 카메라에서 같은 실제 골대다. left와 right도 같은 물리적 터치라인을 기준으로 한다.
3. 각 창에서 Enter로 선을 확정한다. AutoROI는 두 영상의 선을 직접 맞춰 Zoom에서 Wide로 변환한다.
4. Zoom이 담당할 지면 영역의 둘레를 클릭한 다음 미리보기에서 Enter로 저장한다. 결과는 output/registration에 저장된다.

두 카메라 모두 육상 트랙 바깥 경계까지 분석한다. 그 안에서 Zoom은 지정한 담당 구역을, Wide는 나머지 구역을 맡는다. 원본 검출 CSV에는 경계에서 제외한 관측도 기록한다. 고정 카메라의 위치·각도나 영상이 바뀌면 AutoROI를 다시 실행한다. ROI가 입력 영상보다 오래되면 main.py가 실행을 멈춘다.

## 검출 및 추적
```powershell
python src/main.py --camera wide --limit 100 --preview
python src/main.py --camera zoom --limit 100 --preview
python src/main.py --camera both
```
각 실행은 해당 카메라의 결과 파일을 덮어쓴다. 검출은 `settings.json`의 `detect_fps`(기본 20, 맵과 같은 속도) 간격으로 수행하며, 나머지 프레임은 디코딩만 하고 넘긴다. `--detect-fps 0`이면 모든 프레임을 검출한다. ByteTrack의 `track_buffer`는 검출한 프레임 수 기준이므로 `detect_fps`를 바꾸면 함께 조정한다(20fps에서 40 = 2초). `quantize: 16`은 CUDA에서 FP16 추론을 쓴다. 멀리 있는 트랙 이용자를 위해 Wide만 `cameras.wide.detector.imgsz` 2560으로 검출한다. `*_detected.mp4`는 `detected_video_scale`(기본 0.5) 크기로 저장하며, CSV 좌표는 항상 원본 해상도 기준이다. --limit 없이 실행하면 전체 영상 처리. --preview 중 Esc로 중단 가능. 각 영상은 순차 처리하며 독립 tracker를 사용한다.

output/wide 및 output/zoom에 detected.mp4, tracks.csv, raw_tracks.csv, reference.png, metadata.json, detection_stats.csv, roi_preview.png, roi_used.json을 저장한다. raw_tracks는 ROI 이전의 **ID가 부여된** 추적 결과이며 모든 원시 YOLO 후보는 아니다. detection_stats의 detections는 track API 반환 박스 수이며 추적 이전 검출 수를 보장하지 않는다.
CSV의 frame_id는 0부터 시작. timestamp는 영상 로컬 시간이며, 카메라 간 offset이 없으므로 sync_timestamp도 같은 값이다. CAP_PROP_POS_MSEC가 비정상이면 FPS 기반 대체값을 사용하며 횟수를 metadata에 기록한다. 가변 FPS 영상은 정확한 PTS를 별도 확인해야 한다. 출력 MP4는 일정 FPS로 저장된다.
앞쪽 펜스에 가려 잠깐 검출이 끊긴 사람은 `cameras.*.background`(사람이 없는 배경 이미지, `input/*_back.png`)와 `fence_polygon_normalized`(정규화 좌표의 펜스 영역)로 추정 박스를 그려 보여준다. 이 박스는 표시용이며 CSV에는 들어가지 않는다. 배경 이미지가 없으면 이 기능은 꺼진다.
좌표는 원본 디코딩 프레임 픽셀 기준, 왼쪽 위 원점. 렌즈 왜곡 보정 및 영상 안정화는 미구현. ROI는 검출/추적 이후 발 위치로 필터링하므로 경계 객체의 잘림을 방지하지만 추론량은 줄이지 않는다.

### 검출 설정 조정

Wide 영상의 트랙과 농구장 밝기는 `config/settings.json`의 `cameras.wide.outside_roi_contrast`에서 조절한다. `enabled: true`이면 AutoROI의 `zoom_owned` 폴리곤 바깥에만 밝기 채널 CLAHE와 감마 보정을 적용한다. `wide_detected.mp4`와 미리보기에서 YOLO에 입력된 보정 화면 위에 검출 박스를 확인할 수 있다.

| 설정 | 현재값 | 조절 방법 |
|---|---:|---|
| `gamma` | 0.65 | 트랙이 어두우면 0.55, 너무 밝으면 0.8을 시험한다. 1.0은 감마 보정 없이 CLAHE만 적용한다. |
| `clip_limit` | 3.0 | 밝기는 적절한데 사람 윤곽이 흐리면 3.5, 바닥 무늬나 노이즈가 과하면 2.0을 시험한다. |
| `tile_grid_size` | 8 | 가로·세로 각각의 타일 개수다. 먼저 8을 유지하고 밝기와 대비를 조정한다. |

같은 장면에서 `enabled`를 `false`와 `true`로 바꾸며 비교할 때는 `python src/main.py --camera wide --preview`를 사용한다. `--clahe`는 카메라별 외부 보정을 끈 상태에서 전체 프레임에 CLAHE를 적용하는 옵션이다.

~~~powershell
python src/main.py --camera both --imgsz 1280
python src/main.py --camera both --model yolo11m.pt --imgsz 1600 --conf 0.15 --iou 0.7 --clahe
~~~

ByteTrack의 임계값은 config/bytetrack.yaml에서 조정한다. --tracker로 별도 ByteTrack 설정이나 Ultralytics와 호환되는 BoT-SORT YAML 경로를 지정한다. 해상도, 모델, 전처리, 트래커 비교 시 한 번에 한 요인만 바꾸고 결과를 보존한다. 이 구현에서 타일 추론과 Re-ID 임베딩 추출은 제공하지 않는다.

## 운동장 맵

~~~powershell
python src/map_main.py --appearance
~~~

YOLO를 재실행하지 않고 output/wide, output/zoom의 raw_tracks.csv와 detection_stats.csv로 월드 보정, 카메라 간 ID 통합, 궤적 필터링, 활동 분류, 맵 영상을 만든다. AutoROI에서 저장한 흰색 라인을 월드 보정에 재사용한다. `calibration.py`를 따로 실행할 필요는 없다(라인 오차와 오버레이만 확인할 때 `python src/calibration.py`).

- 현장 측량 전에는 config/field_dimensions.json의 dimensions_verified를 false로 유지한다. 길이, 폭, 골·페널티 에어리어 깊이와 폭, 센터 서클 반지름, 페널티 지점 거리를 실측값으로 입력한다. 추가 지면 점은 extra_landmarks에 조사한 월드 좌표로 등록한다.
- map에는 카메라별, 통합 직후, 최종 맵, 그리고 비교 영상 `comparison.mp4`가 저장된다. `comparison.mp4`는 왼쪽에 Wide·Zoom 객체검출 영상(`output/wide/wide_detected.mp4`, `output/zoom/zoom_detected.mp4`)을 위아래로, 오른쪽에 최종 맵을 같은 시점으로 맞춰 보여준다. 검출 영상이 없으면 먼저 main.py를 실행한다. diagnostics에는 실제 발점과 최종 위치의 카메라 역투영 영상, ROI 및 궤적 비교가 저장된다. calibration에는 기준점·역투영 보고가, merged에는 ID 연결·거절·중복 로그가, evaluation에는 동기화 정보와 맵 지표(map_metrics.json)가 저장된다. 동일 변환의 정·역방향 결과는 실제 정확도의 증거로 사용하지 않는다.
- 월드 좌표 변환 결과 및 제외 사유는 world_tracks에 있다. final_tracks의 timestamp와 sync_timestamp는 공통 출력 시간이며, source_timestamp는 측정 원본 영상 시간이다. 빈 원은 보간 또는 이상치 대체 좌표다.
- appearance는 원본 영상의 상체 HSV를 샘플링한다. 여러 샘플이 모이지 않으면 팀을 Unknown으로 유지한다. 팀·색상은 ID 매칭의 보조 증거다.
- `config/map_settings.json`의 `track_stitch`는 트랙 위에서 검출이 끊긴 구간(최대 1.5초)을 같은 사람으로 잇는 기준이다.

지도와 군집 히트맵의 범위는 축구장, 트랙, 양쪽 골대 뒤 공간을 포함한 트랙 외곽 전체다. `config/field_dimensions.json`의 `running_track.outer_m`과 `inner_m`은 Wide 기준 영상을 경기장 좌표로 변환해 추정한 둘레 점들이다. 일부 가려진 곡선은 근사했으며 현장 실측값으로 교체할 수 있다. `calibration/wide_calibration_overlay.png`의 자홍색 선으로 원본 위 경계를 확인한다. 지도는 경계 내부 전체를 그리며, 카메라 사각지대의 점유 상태는 알 수 없다.

맵에는 트랙 레인 구분선(`running_track.lanes`, 기본 8레인)과 농구 코트(`basketball_court`)도 그린다. 코트 위치는 Wide 기준 영상의 코트 모서리를 `H_wide_to_world`로 변환해 추정한 값이다. 라인은 FIBA 규격 비율로 그리며, 실측값이 있으면 `config/field_dimensions.json`에서 바꾼다. `final_map.mp4`, `*_only_map.mp4`, `merged_raw_map.mp4`, `grid_flow.mp4` 오른쪽에는 구역별 현재 인원 표(축구장·농구장·트랙·기타·전체)를 붙인다. 축구장은 터치라인과 골라인 안쪽이고, 기타는 트랙 안쪽에 있지만 축구장과 농구장 밖인 공간과 트랙 바깥이다. 겹쳐서 점 하나로 표시된 사람도 각각 센다. 한글은 맑은 고딕(`C:/Windows/Fonts/malgun.ttf`)으로 쓰며, 글꼴이 없으면 영어로 표시한다.

공통 담당 구역은 기본적으로 Zoom ROI를 월드에 투영해 얻는다. 측량된 경계가 있다면 config/map_settings.json의 zoom_world_polygon에 월드 꼭짓점을 둘레 순으로 입력한다. buffer_m은 경계 양옆 폭을 각각 미터로 지정한다. Wide 결과는 Zoom 누락 때 보완에 사용된다. 투영된 ROI는 output/calibration/roi_projection.json에서 확인할 수 있다.

### 출력 옵션

~~~powershell
python src/map_main.py --mode singles
python src/map_main.py --mode wide
python src/map_main.py --mode zoom
python src/map_main.py --orientation portrait --color person --details
python src/map_main.py --orientation landscape --filter off --skip-video-diagnostics
~~~

세로 지도는 Wide 기준 영상의 위아래와 좌우를 따른다. --color activity/camera/person/team/speed, --filter rts/kalman/off, --marker-size, --text-scale을 지원한다. 기본값은 세로, activity, RTS이다.

### 궤적 기반 활동 분류

`map_main.py`를 실행하면 최종 트랙을 만든 뒤 활동 분류가 자동으로 실행되고, 결과가 output/map에 저장된다. 영상을 다시 처리하지 않고 최종 트랙만 사용한다. 1.5초 윈도우의 속도 중앙값으로 정지·걷기·달리기를 정하고(히스테리시스 적용), 구역과 주변 인원을 더해 네 가지로 나눈다.

| 활동 | 기준 |
|---|---|
| 개인 달리기 | 달리기인데 집단 구기 활동 조건에 해당하지 않음 (주로 트랙 러너) |
| 집단 구기 활동 | 축구장·농구장 안에서 달리거나, 걸어도 방향 전환이 잦거나(`play_turn_dps`) 순간 속도가 높고(`play_peak_mps`), 같은 구장 안 반경 `group_radius_m`(35m) 이내에 다른 사람이 `group_min_others`(2명) 이상 |
| 휴식·대기 | 정지 |
| 도보자 | 걷기 (집단 구기 활동 조건에 해당하지 않음) |

트랙이 너무 짧아(0.5초 미만) 판단할 수 없는 행은 판단 불가로 남긴다. 0.6초보다 짧은 활동 구간은 이웃 구간에 합친다. 기준값은 `config/map_settings.json`의 `activity`에서 조정한다.

- `final_tracks.csv`: zone, motion, activity, activity_label, activity_confidence, nearby_people와 윈도우 특징 컬럼
- `final_map.mp4`: 활동별 색상과 라벨, 오른쪽 "현재 활동" 인원 패널 (`--color camera` 등으로 다른 색상 선택 가능)
- `activity_segments.csv`, `zone_activity_summary.csv`, `activity_timeline.png`, `zone_activity_timeline.png`, `zone_activity_heatmap.png`

기준값만 바꿔 다시 분류할 때는 맵 전체를 다시 만들지 않고 `python src/action_classifier.py`로 output/map을 갱신한다. `--no-activity`를 주면 `map_main.py`는 활동 분류를 건너뛴다. 속도와 위치만 사용하므로 공 차기·앉기 같은 자세 동작은 구분하지 않는다.

## 군집 흐름

~~~powershell
python src/grid_flow.py
~~~

`grid_flow.py`는 output/map/final_tracks.csv를 읽어 트랙 안쪽 경계(`inner_m`) 안쪽(축구장과 골대 뒤 공간)에서만 그리드 교차, 군집 후보, 군집 히트맵을 계산한다. 트랙(바깥 경계와 안쪽 경계 사이)에 있는 사람은 군집 계산에서 제외하고, `grid_flow.mp4`에 흰 점, Global ID, 최근 1.5초 이동 궤적으로 따로 표시한다. 트랙도 군집 계산에 넣으려면 `--no-track-as-objects`를 사용한다.

## 다른 영상 검출만 실행

~~~powershell
python src/detect_clips.py input/wide1.mp4 input/zoom1.mp4 --start 0 --duration 10
~~~

`detect_clips.py`는 AutoROI·맵 없이 main.py와 같은 검출·추적 설정으로 지정한 구간만 처리해 `output/dark/<파일명>_detected.mp4`를 저장한다. 파일명이 `wide`로 시작하면 Wide 설정(imgsz 2560), 아니면 Zoom 설정을 쓴다. ROI와 펜스 가림 보정은 적용하지 않고 모든 프레임을 원본 크기로 저장한다. `--clahe`로 전체 프레임 CLAHE를 켤 수 있다.
