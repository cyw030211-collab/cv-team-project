# 운동장 객체 검출 및 추적 — Version 1

Windows / VS Code / Python 3.10~3.12 권장. 프로젝트 루트에서 터미널 실행.

## 설치
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
활성화가 차단되면 `.venv\Scripts\python.exe`로 python 명령을 대체 가능.
NVIDIA GPU 사용 시 환경에 맞는 CUDA 지원 PyTorch를 별도로 설치해야 할 수 있음.
첫 실행 시 YOLO 가중치 다운로드에 인터넷 필요.

## 입력
input/wide.mp4 및 input/zoom.mp4에 원본 영상을 복사한다.
config/settings.json에서 파일명, 모델, 입력 크기, device를 수정 가능.
device null은 자동 선택, "cpu"는 CPU, 0은 첫 CUDA GPU.

## 흰색 라인으로 보정 및 ROI 설정
```powershell
python src/auto_roi.py --improved --wide-start 5 --zoom-start 5
```
1. Wide에서 이름에 해당하는 흰색 선을 따라 드래그한다. Zoom에서 같은 실제 선을 선택한다. 두 영상에 공통으로 보이는 길이 방향 2개와 폭 방향 2개 이상이 필요하다. 예를 들어 페널티 박스 양옆 선, 박스 앞선, 중앙선을 사용할 수 있다.
2. N/B로 선 이름을 넘기고, X로 삭제하고, U로 되돌린다. near는 두 카메라에서 같은 실제 골대다. left와 right도 같은 물리적 터치라인을 기준으로 한다.
3. 각 창에서 Enter로 선을 확정한다. AutoROI는 두 영상의 선을 직접 맞춰 Zoom에서 Wide로 변환한다.
4. Zoom이 담당할 지면 영역의 둘레를 클릭한 다음 미리보기에서 Enter로 저장한다. 결과는 output/improved/registration에 저장된다.
두 카메라 모두 육상 트랙 바깥 경계까지 분석한다. 그 안에서 Zoom은 지정한 담당 구역을, Wide는 나머지 구역을 맡는다. 원본 검출 CSV에는 경계에서 제외한 관측도 기록한다. 고정 카메라의 위치·각도나 영상이 바뀌면 AutoROI를 다시 실행한다.

## 실행
```powershell
python src/main.py --camera wide --limit 100 --preview
python src/main.py --camera zoom --limit 100 --preview
python src/main.py --camera both
```
각 실행은 해당 카메라의 결과 파일을 덮어쓴다. 검출은 `settings.json`의 `detect_fps`(기본 20, 맵과 같은 속도) 간격으로 수행하며, 나머지 프레임은 디코딩만 하고 넘긴다. `--detect-fps 0`이면 모든 프레임을 검출한다. ByteTrack의 `track_buffer`는 검출한 프레임 수 기준이므로 `detect_fps`를 바꾸면 함께 조정한다(20fps에서 40 = 2초). `quantize: 16`은 CUDA에서 FP16 추론을 쓴다. 멀리 있는 트랙 이용자를 위해 Wide만 `cameras.wide.detector.imgsz` 2560으로 검출한다. `*_detected.mp4`는 `detected_video_scale`(기본 0.5) 크기로 저장한다. `improved_settings.json`의 `track_stitch`는 트랙 위에서 검출이 끊긴 구간(최대 1.5초)을 같은 사람으로 잇는 기준이다. --limit 없이 실행하면 전체 영상 처리. --preview 중 Esc로 중단 가능. 각 영상은 순차 처리하며 독립 tracker를 사용한다.

## 출력
output/wide 및 output/zoom에 detected.mp4, tracks.csv, raw_tracks.csv, reference.png, metadata.json, detection_stats.csv 저장. ROI가 있으면 roi_preview.png 및 roi_used.json 추가. raw_tracks는 ROI 이전의 **ID가 부여된** 추적 결과이며 모든 원시 YOLO 후보는 아니다. detection_stats의 detections는 track API 반환 박스 수이며 추적 이전 검출 수를 보장하지 않는다.
CSV의 frame_id는 0부터 시작. timestamp는 영상 로컬 시간, sync_timestamp는 timestamp+offset_seconds. offset 기본값 0은 동기화 검증을 뜻하지 않는다. CAP_PROP_POS_MSEC가 비정상이면 FPS 기반 대체값을 사용하며 횟수를 metadata에 기록한다. 가변 FPS 영상은 정확한 PTS를 별도 확인해야 한다. 출력 MP4는 일정 FPS로 저장된다.
좌표는 원본 디코딩 프레임 픽셀 기준, 왼쪽 위 원점. Homography 기준점은 reference.png와 같은 좌표계에서 선택한다. 현재 렌즈 왜곡 보정 및 영상 안정화는 미구현. 필요하면 두 작업을 ROI 지정 및 검출 전에 동일하게 적용하고 기준 프레임을 다시 생성한다.
ROI는 검출/추적 이후 발 위치로 필터링하므로 경계 객체의 잘림을 방지하지만 추론량은 줄이지 않는다. Global ID, 영상 동기화 자동 추정, 실제 운동장 좌표계 Homography, SAHI tiling, 실제 속도 계산은 후속 단계이며 포함하지 않는다. 자동 ROI는 영상 간 지면 Homography만 계산하며 실제 미터 좌표 변환은 후속 단계이다. 경계에서 검출 누락/중복 또는 ID 변경이 발생할 수 있으므로 raw_tracks를 이용한 Global ID 통합 및 경계 보완이 필요하다.

## 개선된 축구장 맵 및 검증

아래 명령은 CV_Version1_AutoROI 디렉터리에서 기존 가상환경을 활성화한 상태로 실행한다. 필요한 패키지는 requirements.txt에 있다. pip 없는 uv 가상환경이라면 uv pip install -r requirements.txt를 사용할 수 있다. 기본 실행은 YOLO를 재실행하지 않고 기존 raw_tracks.csv 및 detection_stats.csv를 사용한다. 원래 output의 wide, zoom, registration, map은 기준 결과로 보존한다.

~~~powershell
python src/improved_map.py --appearance
~~~

- 새 결과는 output/improved에 저장된다. evaluation/baseline_source.zip에는 변경 전 코드, 설정, 문서와 테스트가 있다.
- 현장 측량 전에는 config/field_dimensions.json의 dimensions_verified를 false로 유지한다. 길이, 폭, 골·페널티 에어리어 깊이와 폭, 센터 서클 반지름, 페널티 지점 거리를 실측값으로 입력한다. 추가 지면 점은 extra_landmarks에 조사한 월드 좌표로 등록한다.
- AutoROI에서 저장한 흰색 라인을 월드 보정과 맵에서 재사용한다.
- map에는 카메라별, 통합 직후, 최종 맵과 원본 비교가 저장된다. diagnostics에는 실제 발점과 최종 위치의 카메라 역투영 영상, ROI 및 궤적 비교가 저장된다. calibration에는 기준점·역투영 보고가, merged에는 ID 연결·거절·중복 로그가 저장된다. 동일 변환의 정·역방향 결과는 실제 정확도의 증거로 사용하지 않는다.
- 월드 좌표 변환 결과 및 제외 사유는 world_tracks에 있다. final_tracks의 timestamp와 sync_timestamp는 공통 출력 시간이며, source_timestamp는 측정 원본 영상 시간이다. 빈 원은 보간 또는 이상치 대체 좌표다.
- appearance는 기존 영상의 상체 HSV를 샘플링한다. 여러 샘플이 모이지 않으면 팀을 Unknown으로 유지한다. 팀·색상은 ID 매칭의 보조 증거다.

### 원본 영상부터 맵 생성

~~~powershell
python src/auto_roi.py --improved --wide-start 5 --zoom-start 5
python src/main.py --camera both --improved --wide-start 5 --zoom-start 5
python src/calibration.py
python src/improved_map.py --track-source improved --appearance --zoom-offset 0
python src/grid_flow.py
~~~

지도와 군집 히트맵의 범위는 축구장, 트랙, 양쪽 골대 뒤 공간을 포함한 트랙 외곽 전체다. `config/field_dimensions.json`의 `running_track.outer_m`과 `inner_m`은 현재 Wide 기준 영상을 경기장 좌표로 변환해 추정한 둘레 점들이다. 일부 가려진 곡선은 근사했으며 현장 실측값으로 교체할 수 있다. `calibration/wide_calibration_overlay.png`의 자홍색 선으로 원본 위 경계를 확인한다. 지도는 경계 내부 전체를 그리며, 카메라 사각지대의 점유 상태는 알 수 없다.

`grid_flow.py`는 트랙 안쪽 경계(`inner_m`) 안쪽(축구장과 골대 뒤 공간)에서만 그리드 교차, 군집 후보, 군집 히트맵을 계산한다. 트랙(바깥 경계와 안쪽 경계 사이)에 있는 사람은 군집 계산에서 제외하고, `grid_flow.mp4`에 흰 점, Global ID, 최근 1.5초 이동 궤적으로 따로 표시한다. 트랙도 군집 계산에 넣으려면 `--no-track-as-objects`를 사용한다.

맵에는 트랙 레인 구분선(`running_track.lanes`, 기본 8레인)과 농구 코트(`basketball_court`)도 그린다. 코트 위치는 Wide 기준 영상의 코트 모서리를 `H_wide_to_world`로 변환해 추정한 값이다. 라인은 FIBA 규격 비율로 그리며, 실측값이 있으면 `config/field_dimensions.json`에서 바꾼다. `final_map.mp4`, `*_only_map.mp4`, `merged_raw_map.mp4`, `grid_flow.mp4` 오른쪽에는 구역별 현재 인원 표(축구장·농구장·트랙·기타·전체)를 붙인다. 축구장은 터치라인과 골라인 안쪽이고, 기타는 트랙 안쪽에 있지만 축구장과 농구장 밖인 공간과 트랙 바깥이다. 겹쳐서 점 하나로 표시된 사람도 각각 센다. 한글은 맑은 고딕(`C:/Windows/Fonts/malgun.ttf`)으로 쓰며, 글꼴이 없으면 영어로 표시한다.

기존 `output/improved`의 전체 프레임 검출 CSV를 재사용하여 별도 폴더에 결과를 생성하려면 다음 명령을 사용한다. 기존 CSV를 만든 영상과 등록 정보가 일치해야 한다.

~~~powershell
..\.venv-gpu\Scripts\python.exe src/improved_map.py --track-source improved --appearance --zoom-offset 0 --output-dir output/track_extent
..\.venv-gpu\Scripts\python.exe src/grid_flow.py --input output/track_extent/map/final_tracks.csv --output-dir output/track_extent/grid_flow
~~~

오프셋 0은 두 영상의 5초 시점이 같은 장면일 때 사용한다. calibration.py는 Wide를 경기장 미터 좌표에 맞춘 뒤 직접 정합을 연결해 Zoom의 미터 좌표를 구한다. 라인별 오차와 경기장 오버레이도 저장한다. improved_map.py는 같은 보정을 실행하므로 맵을 바로 만들 때는 calibration.py 실행을 생략할 수 있다. 독립 검증 오차는 별도 측정이 필요하다.

공통 담당 구역은 기본적으로 기존 Zoom ROI를 월드에 투영해 얻는다. 측량된 경계가 있다면 config/improved_settings.json의 zoom_world_polygon에 월드 꼭짓점을 둘레 순으로 입력한다. buffer_m은 경계 양옆 폭을 각각 미터로 지정한다. Wide 결과는 Zoom 누락 때 보완에 사용된다. 원본 영상별 ROI는 유지되며 새 ROI는 output/improved/calibration/roi_projection.json에서 비교할 수 있다.

### 시간 검증 및 출력 옵션

config/improved_settings.json의 zoom_offset_s=0.27은 초기 추정값이다. 공통 사건의 로컬 시간 쌍을 sync_events에 입력한다. 예시 형태는 [{"wide_s": 12.34, "zoom_s": 12.07}]이며 실제 영상의 사건으로 값을 교체한다. 5초 이상 떨어진 두 사건부터 선형 드리프트를 추정한다. --zoom-offset은 수동 사건 산출값보다 우선한다. 개선 코드는 raw CSV의 timestamp를 사용하고 기존 sync_timestamp를 다시 보정하지 않는다. 다른 사건을 촬영했다면 same_capture를 false로 두고 단독 출력한다. FFmpeg가 설치되어 있으면 오디오 초기 추정을 별도로 실행할 수 있다.

~~~powershell
python src/audio_sync.py --max-offset 3
python src/improved_map.py --mode singles
python src/improved_map.py --mode wide
python src/improved_map.py --mode zoom
python src/improved_map.py --zoom-offset 0.27 --orientation portrait --color person --details
python src/improved_map.py --orientation landscape --filter off --skip-video-diagnostics
~~~

세로 지도는 Wide 기준 영상의 위아래와 좌우를 따른다. --color camera/person/team/speed, --filter rts/kalman/off, --marker-size, --text-scale을 지원한다. 기본값은 세로, camera, RTS이다. 개선 파이프라인 출력은 재실행 시 같은 output/improved 위치에 갱신되므로 여러 실험을 보존할 때는 실행 결과를 별도로 복사한다.

시스템 FFmpeg가 없다면 선택 패키지 imageio-ffmpeg를 가상환경에 설치할 수 있다. 오디오 상관 피크는 초기 추정값이며, 결과는 evaluation/audio_sync_estimate.json에 저장된다.

### 선택적 검출·추적 재실행

Wide 영상의 트랙과 농구장 밝기는 `config/settings.json`의 `cameras.wide.outside_roi_contrast`에서 조절한다. `enabled: true`이면 실제 로드된 AutoROI의 `zoom_owned` 폴리곤 바깥에만 밝기 채널 CLAHE와 감마 보정을 적용한다. `wide_detected.mp4`와 미리보기에서 YOLO에 입력된 보정 화면 위에 검출 박스를 확인할 수 있다.

| 설정 | 기본값 | 조절 방법 |
|---|---:|---|
| `gamma` | 0.85 | 트랙이 어두우면 0.75, 너무 밝으면 0.95를 시험한다. 1.0은 감마 보정 없이 CLAHE만 적용한다. |
| `clip_limit` | 2.0 | 밝기는 적절한데 사람 윤곽이 흐리면 2.5, 바닥 무늬나 노이즈가 과하면 1.5를 시험한다. |
| `tile_grid_size` | 8 | 가로·세로 각각의 타일 개수다. 먼저 8을 유지하고 밝기와 대비를 조정한다. |

같은 장면에서 `enabled`를 `false`와 `true`로 바꾸며 비교할 때는 `python src/main.py --camera wide --improved --preview`를 사용한다. 이 비교는 추가 플래그 없이 실행한다. 기존 `--clahe`는 카메라별 외부 보정을 끈 상태에서 전체 프레임에 CLAHE를 적용하는 옵션이다. 실행할 때마다 Wide 검출 영상과 CSV가 갱신된다.

~~~powershell
python src/main.py --camera both --improved --imgsz 1280
python src/main.py --camera both --improved --model yolo11m.pt --imgsz 1600 --conf 0.15 --iou 0.7 --clahe
python src/improved_map.py --track-source improved --appearance
~~~

ByteTrack의 임계값은 config/bytetrack.yaml에서 조정한다. --tracker로 별도 ByteTrack 설정이나 Ultralytics와 호환되는 BoT-SORT YAML 경로를 지정한다. 해상도, 모델, 전처리, 트래커 비교 시 한 번에 한 요인만 바꾸고 결과를 보존한다. 이 구현에서 타일 추론과 Re-ID 임베딩 추출은 제공하지 않는다. 라벨·측량 데이터 없이 mAP, ID 정확도, 실제 위치 정확도를 산출하지 않는다.

### 테스트

~~~powershell
python -B -m unittest discover -s tests -v
~~~
