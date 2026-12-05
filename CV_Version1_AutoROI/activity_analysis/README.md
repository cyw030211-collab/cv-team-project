# 운동장 활동·공간 이용 분석

기존 사람 검출·추적·Homography 결과를 읽는 독립 분석 모듈이다. 원본 CSV, Global ID, 기존 브랜치와 작업 중이던 README·`src/ball_detection.py`는 수정하지 않았다. 현재 작업 브랜치는 `chanyoung/cv-project`이므로 브랜치를 전환하지 않고 별도 디렉터리에 구현했다. 최신 `feat/group-analysis` 파일을 읽어 비교용 스냅샷으로 고정했다.

`version1.mp4`와 `version1_zoom.mp4`로 실행한 결과·재현 명령은 [VERSION1_REPORT.md](VERSION1_REPORT.md)에 있다. 원본 두 영상과 전체 운동장 맵을 함께 보여주는 결과는 `../runs/version1_complete/review/version1_activity_review.mp4`다. `candidate_cluster_id`와 `candidate_groups.csv`는 확정되지 않은 공간 집단을 보존하며 확정 `cluster_id`와 구분한다.

공 필수 조건을 풀고 운동장 안의 집단 문맥으로 soccer 후보를 표시한 새 실험은 [SOCCER_POLICY.md](SOCCER_POLICY.md)에 있다. `--soccer-policy pitch-context`로 선택하며, 한 집단/두 집단 관계의 불확실성은 별도 열로 남긴다. 트랙 걷기·달리기는 `track_motion.py`에서 원천 tracklet별로 분류한다.

지도 배경은 기존 전체 운동장 레이아웃을 기본으로 사용한다. `stadium_layout.json`은 `outputs/last_stadium_full/manifest.json`에 저장된 트랙과 양쪽 농구장의 배치를 보존한 표시용 설정이다. 이 설정이 분석용 `zones.json`의 실측·관측 검증을 대신하지 않는다. 최신 지도·영상은 `../runs/activity_stadium_map/D/`에 있다. 별도 4카메라 결과의 트랙·농구장 관측은 `outputs/last_stadium*`에 있으며 현재 Wide/Zoom 분석과는 다른 입력이다.

이미 계산한 CSV를 기존 운동장 맵에 다시 표시할 때는 다음 명령을 사용한다. 분류와 좌표를 재계산하지 않는다.

```powershell
.\.venv-activity\Scripts\python.exe CV_Version1_AutoROI/activity_analysis/rerender.py --run CV_Version1_AutoROI/runs/activity_verified --out CV_Version1_AutoROI/runs/stadium_new
```

2026-12-05 검증 결과와 알려진 실패는 [REPORT.md](REPORT.md), 외부 소스·라이선스 검토는 [SOURCE_REVIEW.md](SOURCE_REVIEW.md)에 있다. 주요 결과는 `../runs/activity_verified/`, 합성 실험은 `../runs/activity_synthetic_verified/`, 실제 공 후보는 `../runs/ball_candidates_01/`에 저장한다. `runs/`는 기존 저장소 규칙에 따라 Git에서 제외된다.

실행은 저장소 루트의 PowerShell 기준이다. Python 3.11 이상을 대상으로 작성했고, 실제 테스트는 3.12.10에서 했다. 루트 `pyproject.toml`은 Python 3.14를 요구하지만 이 모듈의 독립 가상환경과는 별개다.

```powershell
# python이 PATH에 등록된 환경
python -m venv .venv-activity
.\.venv-activity\Scripts\python.exe -m pip install -r CV_Version1_AutoROI/activity_analysis/requirements.txt
.\.venv-activity\Scripts\python.exe -m pytest CV_Version1_AutoROI/activity_analysis/tests CV_Version1_AutoROI/activity_analysis/baseline_snapshot -q -p no:cacheprovider
.\.venv-activity\Scripts\python.exe CV_Version1_AutoROI/activity_analysis/run.py --out CV_Version1_AutoROI/runs/activity_new
.\.venv-activity\Scripts\python.exe CV_Version1_AutoROI/activity_analysis/scenarios.py --out CV_Version1_AutoROI/runs/synthetic_new
```

현재 PC에서 가상환경 생성에 사용한 인터프리터는 `C:\Users\topye\AppData\Local\Python\pythoncore-3.12-64\python.exe`다. 정확한 테스트 버전은 `requirements-tested-py312.txt`에 있다. 이미 있는 출력 경로를 지정하면 종료하므로 재실행 시 새 `--out`을 선택한다. `--source`, `--settings`, `--zones`, `--ball-csv`, `--no-video`로 입력과 출력을 제어한다.

```mermaid
flowchart LR
  CSV[저장된 사람 관측과 원천 불확실성] --> REF[기존 군집·부분 판정·히스테리시스]
  CSV --> MOVE[연속 구간·단기 행동·장기 이동 특징]
  MOVE --> PAT[정규화된 이동 패턴]
  BALL[별도 공 후보 및 검증된 공 입력] --> POS[미터 단위 소유 후보·반복 상호작용]
  REF --> FUSE[활동·집단 유지와 근거 점수]
  MOVE --> FUSE
  PAT --> FUSE
  POS --> FUSE
  FUSE --> OUT[CSV·JSON·관측 점유 지도·영상]
```

| 파일 | 역할 |
|---|---|
| `baseline_bridge.py`, `baseline_snapshot/` | 기존 Sliding Window·graph·Jaccard·Hungarian·분리/교류·Partial Decision·Hysteresis 보존 및 비교 |
| `movement.py` | 원천 segment/누락/급격한 점프/불확실성 분리, 최소제곱·단측 차분, 속도·가속도·방향·거리·정지·직진성·규칙성 |
| `patterns.py` | 정규화 Quick Shift와 같은 추적 구간의 속도 지속성; 사회적 집단과 별도 ID |
| `ball.py`, `detect_ball.py` | 독립 YOLO 후보·짧은 후보 tracklet, 지면 투영, 소유 후보 확인·만료·공별 반복 교류 |
| `engine.py` | 짧은 Action과 긴 Activity 분리, 새 러너의 잘못된 진입 억제, 기존 구성원·확정 분리/병합의 신뢰 유지 |
| `spatial.py` | 실제 관측 셀·면적·ID·초·중첩·구역 이용, hull/ellipse 비교, 지도·히트맵·영상 |
| `evaluation.py`, `scenarios.py`, `tests/` | 공통 입력의 Baseline/A/B/C/D 비교, 10종 합성 시나리오, 분류·집단·시간 지표 |
| `settings.json` | 검증 전 초기 규칙 임계값. 최적값이나 보정된 확률이라는 주장은 하지 않음 |

`Baseline`은 기존 combined 공간 군집과 ID를 유지하고 의미 활동은 보류한다. A는 이동 특징, B는 A+이동 패턴에 의한 진입 검증, C는 기존 집단+공 상호작용, D는 전체를 사용한다. 연속 구간 검사와 이동 특징 로깅은 모든 variant가 공유하며, ablation은 **판정에 사용하는 증거 경로**를 비교한다. 시간 지표는 공통 원천 군집 계산과 렌더링을 제외한 판정 루프 시간이다. Baseline에는 원래 의미 활동 분류기가 없으므로 합성 활동 F1=0을 원래 군집 알고리즘의 정확도가 0이라는 뜻으로 해석하면 안 된다.

각 variant의 `people.csv`는 모든 유효한 원천 measured 행을 한 번씩 유지한다. `source_segment`와 `continuous_segment`는 원천 구간과 분석용 연속 구간을 구분한다. 분석용 구간은 Global ID를 재할당하거나 실제 사람의 동일성을 복원한 결과가 아니다. `action`은 짧은 속도창, `activity`는 장기 이동·집단·상호작용의 결과다. `motion_pattern_id`는 사회적 집단 ID가 아니다. `evidence_score`는 보정되지 않은 규칙 점수다. `group_state`가 provisional/temporarily retained인 경우 확정 결과와 구분한다.

`groups.csv`, `group_duration_exchange.csv`, `events.csv`는 구성원·중심·집단 상태·면적·지속·교류·생애주기를 제공한다. `events.csv`는 보존된 **원천 공간 집단**의 생성·분리·병합·소멸 이벤트다. 강화된 구성원 판정으로 실제 표시되는 구성원과 인원수는 `groups.csv`를 기준으로 확인한다. 존재하지 않는 사람을 유지 기간 동안 그리거나 세지 않는다. `timeline.csv`에는 활동별 관측 ID 수·비율·집단 수를 기록한다. `occupancy.csv`, `zones.csv`, `overlap.csv`는 ID·초, 점유 시간, 밀도와 동시 같은 셀 중첩 면적·시간을 제공한다. 격자 면적은 관측 해상도에 따른 셀 면적이며 실제 신체 면적이나 전체 활동 영역의 확정치가 아니다. hull과 ellipse는 비교용이고, 관측되지 않은 내부를 채우지 않는다. 중첩 셀은 색을 나누어 표시한다.

실제 공 후보 생성은 기존 ultralytics/torch 환경에서 별도로 실행한다. 사람 검출은 다시 실행하지 않는다.

```powershell
& 'C:\Users\topye\AppData\Local\Programs\Python\Python314\python.exe' CV_Version1_AutoROI/activity_analysis/detect_ball.py --video CV_Version1_AutoROI/input/zoom.MOV --weights yolo11n.pt --calibration CV_Version1_AutoROI/output/improved/map/world_calibration.json --camera zoom --out CV_Version1_AutoROI/runs/ball_candidates_new --stride 10 --imgsz 1280 --confidence 0.15
.\.venv-activity\Scripts\python.exe CV_Version1_AutoROI/activity_analysis/run.py --out CV_Version1_AutoROI/runs/activity_with_candidates_new --ball-csv CV_Version1_AutoROI/runs/ball_candidates_new/ball_candidates.csv
```

임의 모델 다운로드는 하지 않는다. 로컬 가중치에 `sports ball` 클래스가 있어야 한다. 후보는 항상 `ground_validated=False`로 출력된다. 단일 Homography로 공 중심을 투영했다고 공이 지면에 있다는 뜻은 아니다. 실제 공·지면·시간·ID 검증이 있어야 별도 검증 입력을 만들 수 있다. 검증되지 않은 값을 일괄 true로 바꾸면 안 된다. 입력 CSV 필수 열은 다음과 같다.

```text
time_s,ball_id,x_m,y_m,camera,confidence,ground_validated
```

`time_s`는 사람 CSV와 같은 동기화 시간축, 위치는 같은 미터 지면 좌표계여야 한다. 여러 공은 별도 ID가 필요하다. 입력 구간 밖의 공 행은 사용하지 않고 `comparison.json`에 개수를 기록한다. 공이 없거나 미검증이면 실제 축구 판정을 만들지 않는다. 트랙·농구장 경계와 해당 구역 관측이 미검증이면 `zones.csv`에서 unavailable/null로 표시한다.

지도와 영상의 전체 사각형은 보정된 축구장 경계이며 그 내부가 모두 관측되었다는 뜻은 아니다. 현재 실제 결과는 관측 범위와 구간의 제약 때문에 러닝·축구의 확정 영역이 비어 있다. 장기 행동 라벨이 없는 짧은 달리기 Action을 러닝 Activity로 바꾸지 않는다. 개인 체류와 기타 집단 활동은 위치 기반 추정이며 운동 종목·의도나 실제 참가 여부의 정답을 대신하지 않는다.

향후 지도학습은 `people.csv`의 수치 특징을 입력으로 `individual_activity`/집단 규칙을 교체할 수 있다. 충분한 사람이 직접 판정한 Action·Activity·집단·공 라벨을 확보한 뒤, 세션/사람 단위 분할과 미지 클래스 보류, 점수 보정, 실제 F1 검증을 별도로 해야 한다. 현재 Random Forest를 학습하거나 실제 정확도를 추정하지 않았다.
