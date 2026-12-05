# 운동장 공간 이용 분석

팀원 파이프라인의 `output/improved`에 저장된 결과를 읽어 공간적 이용 집단 후보를 분석합니다. 시간축은 저장된 맵 설정을 따릅니다. 이 실행에서 카메라 간 오프셋을 추정하거나 기존 추적 결과를 재처리하지 않습니다.

## 재현 실행

Windows PowerShell에서 저장소를 내려받고 Python 3.11 전용 가상환경을 만듭니다. 검증 환경은 **Python 3.11.9 64비트**, **NumPy 2.4.6**, **SciPy 1.17.1**, **OpenCV 4.14.0.94**였습니다. Python Launcher로 3.11을 선택할 수 없다면 설치된 Python 3.11의 `python.exe` 경로로 가상환경 생성 명령을 실행합니다. 군집 분석에는 GPU, 원본 영상, YOLO 모델 가중치가 필요하지 않습니다.

```powershell
git clone --branch feat/group-analysis --single-branch https://github.com/cyw030211-collab/cv-team-project.git
Set-Location .\cv-team-project\CV_Version1_AutoROI
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\group_analysis\requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m unittest discover -s .\group_analysis -p 'test_*.py' -v
.\.venv\Scripts\python.exe -B -m unittest discover -s .\tests -p 'test_*.py' -v
```

### 필요한 저장 데이터

아래 파일은 모두 이 브랜치에 이미 들어 있습니다. 경로는 `CV_Version1_AutoROI` 기준입니다.

- `output/improved/map/`의 `final_tracks.csv`, `global_id_mapping.json`, `world_calibration.json`, `field_map_config.json`, `field_map.png`
- `output/improved/merged/`의 `ambiguous_matches.csv`, `duplicate_tracks.csv`
- `group_analysis/`의 `zones.json`, `activity_settings.json`, `activity_stability_settings.json`
- 단독 실행의 카메라별 원천 관측 감사에도 `output/improved/wide/`의 `wide_raw_tracks.csv`, `wide_roi_used.json`, `output/improved/zoom/`의 `zoom_raw_tracks.csv`, `zoom_roi_used.json`, `output/improved/world_tracks/`의 `wide_rejected_tracks.csv`, `zoom_rejected_tracks.csv`를 씁니다.

### 결합 모드에서 MAP 생성

시공간 군집 분석, 부분 판정, 히스테리시스를 적용하고 Convex Hull로 표시합니다. 한 번 사용한 실행 이름은 새 이름으로 바꾸세요.

```powershell
.\.venv\Scripts\python.exe -B .\group_analysis\run.py --mode activity --stability combined --display hull --run-name group_activity_team_01
Start-Process .\runs\group_activity_team_01\activity_map.mp4
```

`runs/group_activity_team_01/`에 `activity_map.mp4`, `activity_per_frame.csv`(판정과 구성원), `activity_events.csv`, `activity_evidence.csv`가 저장됩니다.

과거 실험의 `combined_activity_map.mp4`와 같은 제목·구성의 영상과 네 정책의 비교도 저장소 파일만으로 생성할 수 있습니다.

```powershell
.\.venv\Scripts\python.exe -B .\group_analysis\evaluate_stability.py --display hull --run-name group_activity_team_compare_01
Start-Process .\runs\group_activity_team_compare_01\combined_activity_map.mp4
```

`runs/group_activity_team_compare_01/`에서 `combined_activity_map.mp4`, `four_policy_comparison.mp4`, `real_frames.csv`, `real_windows.csv`, `real_events.csv`를 확인할 수 있습니다. 기본 입력에서 결합 모드는 **619프레임(20fps)**, **전체 판단 보류 579프레임**, **전체 보류 중 두 군집을 부분 확정한 10프레임**이 재현 기준입니다. 인코더가 다르면 MP4 해시가 달라질 수 있으며, 재현 여부는 프레임별 판정·구성원과 관계 근거 CSV로 비교합니다. 이전 기준선의 `activity_per_frame.csv`가 있는 경우 `--reference-run <기존 실행 폴더>`를 붙이면 `activity` 모드의 기존 기록과도 대조합니다.

## 구역과 관측 범위

- 축구장은 저장된 보정의 100×68m 다각형을 사용합니다. 필드 내부의 실제 관측 위치를 이동 상태에 관계없이 모두 포함합니다.
- 트랙과 두 농구장 및 반코트의 다각형은 `zones.json`에 분리했습니다. 영상에서 정확히 연결할 수 있는 외부 지면 좌표와 구역 경계가 확보되기 전까지 비워 둡니다. 경기장 밖 관측은 기존 투영에서 제거되므로 영상에 구역이 보여도 최종 CSV에 해당 구역의 관측은 없습니다.
- 외부 구역을 사용하려면 같은 지면 좌표계의 경계, 농구장 중앙선을 포함한 각 반코트 다각형, 외부 표식으로 검증된 좌표와 그 범위를 포함하는 관측 데이터가 필요합니다. 구역 설정만 채우면 누락된 지면 관측을 복원할 수 없습니다.

## 집계 기준

- 측정 상태이면서 실제 관측으로 저장된 최종 위치만 셉니다. 보간, 필터에서 제외된 관측, 미확정 구역의 관측값을 구분합니다.
- 저장된 글로벌 ID는 프레임에서 한 번만 집계합니다. 기존 동시각 모호 후보 로그에서 서로 다른 Wide·Zoom ID가 함께 나타난 경우, 한 ID당 최대 한 쌍이라는 조건으로 가능한 인원 범위를 기록합니다. 개별 ID와 위치는 유지합니다. 범위는 로그가 포착한 후보에 대한 조건부 추정치이며 검출 누락이나 오병합을 측정하지 않습니다.
- 축구장에는 필드 내부의 관측을 한 집단 후보로 표시합니다. 농구장과 트랙은 각 구역 안에서 DBSCAN을 사용하고, 밀집군에 속하지 않는 점도 보존합니다. 기본 탐색 반경은 3m, 최소 인원은 2명입니다. 짧은 공백에서 군집 ID를 최대 0.65초 유지합니다. 관측 없는 동안에는 점과 면을 생성하지 않습니다.
- 순간 Convex Hull과 90% 마할라노비스 반경으로 만든 분산 타원, 최근 2초의 2m 격자 점유를 함께 제공합니다. Hull과 타원은 사람 사이의 빈 공간을 포함할 수 있습니다. 격자 면적은 점이 들어간 셀의 전면적 합이라 실제 점유 면적과 차이가 날 수 있습니다.
- 농구장의 양쪽 인원만으로 풀코트를 판정하지 않습니다. 양쪽 관측이 일정 시간 지속되고 저장 시간축이 검증됐으며, 같은 ID의 최근 측정 궤적에서 충분한 중앙선 통과가 확인돼야 합니다. 서로 다른 밀집군이 양쪽에 지속되고 통과 증거가 없을 때 독립 사용 후보를 기록합니다. 관측과 구역 근거가 없으면 판단 불가입니다.
- 이용 시간은 관측이 있었던 샘플의 시간 합입니다. 사람·초는 관측 인원×샘플 길이의 합입니다. 마지막 샘플의 가중치는 저장된 공통 종료 시각에서 자릅니다. 정답 라벨 없이 실제 이용 인원이나 정확도는 추정하지 않습니다.

## 축구장 시공간 활동 집단 모드

같은 `CV_Version1_AutoROI` 디렉터리에서 실행합니다. 기본 모드는 기존 `baseline`이며 기존 결과 형식을 유지합니다.

```powershell
.\.venv\Scripts\python.exe -B .\group_analysis\run.py --mode baseline --run-name baseline_repeat_01
.\.venv\Scripts\python.exe -B .\group_analysis\run.py --mode activity --run-name activity_repeat_01
.\.venv\Scripts\python.exe -B .\group_analysis\run.py --mode compare --run-name group_activity_compare_02
.\.venv\Scripts\python.exe -B .\group_analysis\evaluate_activity.py --run-name group_activity_validation_02
.\.venv\Scripts\python.exe -B -m unittest discover -s .\group_analysis -p 'test_*.py' -v
```

`activity`와 `compare`의 지도 표시는 Convex Hull이 기본입니다. `--display ellipse` 또는 `--display grid`로 개선 모드의 분산 타원과 2m 격자를 선택할 수 있습니다. `compare`의 기준선은 항상 Hull입니다. 누적 히트맵은 어느 모드에서든 기존 프레임별 관측을 누적합니다. 1명은 점, 2명과 일직선 점의 Hull은 선분이며 면적은 0입니다. 순간 Hull 면적, 현재 격자 면적과 최근 격자 면적은 각각 별도 열입니다.

### 방법 선택

단일 프레임 DBSCAN은 가까운 점과 고립점을 빠르게 찾지만, 흩어진 한 집단이 여러 밀집군으로 보이거나 서로 다른 집단의 일시적 접촉으로 연결될 수 있습니다. `(x,y,t)`에 바로 시공간 밀도 군집화를 적용하는 방식은 시간과 거리의 단위 비율에 민감하고, 동일인 단기 연속성과 활동 영역 사이의 교류를 해석하기 어렵습니다. 이동 방향만 비교하면 반대 방향으로 움직이는 같은 경기의 참여자가 분리될 수 있습니다. 이번 구현은 저장된 ID·연속 구간별 최근 궤적을 비교하는 명시적 그래프와 분리·교류 검증을 적용합니다. 거리와 공간 이용은 관측 증거이며 경기 참여 자체는 판정하지 않습니다.

- [Ester 등, DBSCAN 원 논문](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf#page=1)
- [Froyland와 Padberg-Gehle, 불완전 궤적 기반 시공간 군집화](https://doi.org/10.1063/1.4926372)
- [Greene 등, 동적 커뮤니티 추적](https://doi.org/10.1109/ICDMW.2010.32)

### 계산과 판단

1. 저장된 측정 상태의 관측점만 사용합니다. `(글로벌 ID, 연속 구간 번호)`마다 `update_s` 구간에서 위치 중앙값을 계산합니다. 관측 불확실성과 원좌표에서의 보정량이 `max_uncertainty_m`, `max_raw_correction_m`을 넘으면 증거 계산에서 제외합니다. 인접 구간 중앙값 사이의 변위는 `max_speed_mps × 관측 시간차 + jump_margin_m`으로 제한합니다. 단일 프레임의 급격한 점은 `frame_outlier_m + max_speed_mps × 시간차`를 넘으면 Hull과 집계에서 빼고 현재 관측점은 판단 보류로 표시합니다.
2. 최근 `window_s`의 구간을 사용합니다. 관측 구간 수 × `update_s`가 `min_history_s` 이상이며 최근 `member_hold_s`에 등장하고 중복 후보가 다수인 구간의 비율이 `max_ambiguous_fraction` 이하인 ID를 비교합니다. 적격 ID 비율은 `min_eligible_fraction` 이상이어야 합니다. 원천 Global ID는 합치거나 재할당하지 않습니다.
3. 공통 관측이 `min_shared_s` 이상인 ID 쌍에 대해 거리의 75백분위가 `region_distance_m` 이하이고, 거리 ≤ `proximity_m`인 구간 비율이 `proximity_fraction` 이상이거나 개인 활동 격자 Jaccard가 `trajectory_iou` 이상이면 간선을 연결합니다. 공통 이웃이 없는 단독 연결은 제외합니다. 동기화 미검증 시 ID 쌍은 같은 카메라 관측 구간만 비교합니다. 연결 성분은 `min_people` 이상이어야 하며 그룹에 속한 적격 ID 비율이 `min_grouped_fraction`보다 낮으면 판단을 보류합니다.
4. 군집별 활동 범위는 가로·세로 `activity_cell_m`인 격자 셀의 합집합입니다. 영역 중첩은 두 집합의 `교집합 셀 수 / 합집합 셀 수`입니다. 시각별 군집 대표점은 구성원의 좌표 중앙값이며 반경은 그 대표점까지 거리의 80백분위와 격자 반 변 중 큰 값입니다. 대표점 간 거리에서 두 반경을 뺀 값이 `separation_gap_m` 이상인 연속 구간 수 × `update_s`가 `separation_s` 이상이고, 전체 공통 관측 대비 분리 비율이 `separation_fraction` 이상이어야 합니다. 동기화 미검증 시 두 집단이 같은 카메라를 공유하는 구간이 필요합니다.
5. 교류는 자기 집단보다 상대 집단에 `separation_gap_m` 이상 가깝고, 상대 반경에 `separation_gap_m`을 더한 영역 안에 `exchange_dwell_s` 이상 연속 관측된 경우입니다. 교류율은 두 후보에서 이러한 방문이 있었던 ID 수 ÷ 두 영역을 비교할 수 있는 ID 수입니다. `max_exchange_fraction` 및 `max_footprint_iou` 이하와 지속 분리를 모두 충족해야 독립 후보를 수락합니다. 교류율 또는 `merge_footprint_iou` 이상의 중첩으로 결합 후보를 만들 수 있으며, 결합은 별도 지속 조건을 거칩니다. 두 영역을 객관적으로 비교할 관측 수가 적으면 판단을 보류합니다.
6. 반코트는 보정 좌표계의 축구장 길이 축 X의 중점입니다. 낮은 X를 왼쪽으로 정의하며 사진이나 세로 지도 화면의 좌우 방향과 별개입니다. 체류율의 분자는 해당 반코트에서 관측된 ID·구간 수, 분모는 유효 ID·구간 전체입니다. 중앙선 `centerline_margin_m` 이내 관측은 어느 쪽 분자에도 넣지 않습니다. 하나의 군집이 한쪽에서 `half_residence_fraction` 이상이면 한쪽 사용, 분리가 확인된 두 군집이 서로 반대쪽 기준을 각각 충족하면 양쪽 반코트 사용입니다. 전체 사용은 한 군집의 X축 5~95백분위 간격이 길이 × `full_span_fraction` 이상이고 서로 다른 `min_crossing_ids` 이상의 ID가 `crossing_gap_s` 이내에 중앙선 양편에서 기록될 때 후보로 표시합니다. 빈도는 중앙선 통과 수 ÷ 전체 유효 사람·분입니다. 신뢰할 수 없는 카메라 전환은 통과에 쓰지 않습니다. 나머지 독립 다중 군집은 비정형 공간 사용이며, 근거가 부족한 경우 판단 불가입니다.

### 생성, 유지, 분리, 병합, 소멸

- 후보의 구성원 Jaccard 유사도 `교집합 ID 수 / 합집합 ID 수`를 헝가리안 일대일 배정으로 최대화합니다. `id_jaccard` 이상이면 기존 이름을 유지합니다. 신규 생성은 `birth_confirm_s`, 분리와 형태 변경은 `topology_confirm_s`, 병합은 최소 `merge_confirm_s` 동안 `proposal_jaccard` 이상의 유사 후보가 연속해서 관측될 때 확정합니다.
- 독립 분리 확인 시간 5초는 최근 궤적 안에서 **공간적 분리 증거가 연속된 시간**이고, 1.5초는 그 증거로 생성된 **후보가 갱신마다 일관된 시간**입니다. 합성 실험의 전환 시각과 출력 시각 차이에는 두 검증 및 과거 궤적 잔류의 영향이 포함됩니다.
- 분리 때 일대일 배정에서 이어지는 후속 군집이 기존 ID를 유지하고 다른 군집에 신규 ID를 부여합니다. 병합 때도 하나의 기존 ID를 계승합니다. 분리·병합 이벤트의 부모·자식 관계는 교집합을 작은 집합 크기로 나눈 비율 `event_overlap`으로 판정합니다.
- 확인 중이거나 현재 관측이 모호하면 기존 그룹 ID의 현재 측정점만 임시 표시에 남깁니다. 단기 누락을 동반해도 실제 관측점이 없으면 좌표를 그리지 않습니다. 최소 인원의 최근 관측이 `disappear_s` 이상 부족하면 그룹이 소멸합니다. 구성원이 충분히 관측되지만 관계가 모호하면 소멸시키기보다 판단 보류로 유지합니다.
- 확인된 활동 그룹과 연결되지 않은 관측은 개인입니다. 단기 신규 ID, 이상치, 초기 관측 부족, 그룹 관계 미확정은 판단 보류로 표시됩니다. 합성 ID 교체 사례에서 실제 사람의 정답 ID는 평가에만 사용합니다.

### 실험 설정과 출력

10초 창, 최소 3명, 5초 분리, 0.5초 갱신, 90% 반코트 체류, 최대 10% 교류는 초기 후보입니다. 10초는 교류와 분리를 동시에 관찰하기 위한 길이, 5초는 일시적인 접근을 흡수하기 위한 하한, 3명은 고립 개인과 활동 면적을 구분하기 위한 시작점입니다. 16m 근접과 28m 거리 상한은 축구장 스케일의 실험값으로 실제 정답에서 학습한 값이 아닙니다. `activity_settings.json` 또는 `--activity-config`로 수정할 수 있습니다.

- `activity_per_frame.csv`에 확인·표시 군집 수, ID별 구성원, 개인·판단 보류 ID가 기록됩니다. `activity_evidence.csv`는 모든 갱신의 후보 크기, 분리 시간, 교류·중첩과 판정 이유를 기록합니다. `activity_events.csv`에는 네 가지 라이프사이클 이벤트가 들어갑니다. `analysis_summary.json`에 인접 프레임의 구성원 Jaccard, 멤버의 군집 ID 변경과 이벤트 개수를 기록합니다.
- `compare`는 같은 시간축의 `baseline_map.mp4`, `activity_map.mp4`, `baseline_vs_activity.mp4`를 저장합니다. 기준선 CSV는 `baseline/`에 있습니다. 모호한 이전 그룹 윤곽은 임시 표시이며 확인 군집 수와 구분합니다.
- 평가 스크립트는 8개 합성 시나리오를 기본 설정, 6초 창, 짧은 분리·확정 시간, 좁은 근접 범위로 각각 실행합니다. 첫 10초 이후의 모든 프레임을 점수에 포함하고 판단 보류가 빠뜨린 추적 쌍은 Recall을 낮춥니다. Pairwise 정답 쌍은 같은 실제 합성 그룹의 관측 인물 쌍입니다. 정답 소속이 유지된 연속 관측에서 표시 그룹 ID의 스위치를 따로 셉니다. 기존 방식은 4가지 상태를 출력하지 않아 상태 정확도를 산출하지 않습니다.
- 실제 입력에는 활동 집단 정답과 검증된 카메라 동기화가 없습니다. 설정별 상태·이벤트·보류 건수와 관측 사실만 비교합니다. 시야 범위, 필드 바깥 누락, 시간 동기화, 글로벌 ID 단절, 경기 형태와 조밀도에 따라 임계값과 증거 범위를 재검토해야 합니다.

## 부분 판정과 히스테리시스

기존 `--mode activity` 실행은 기존 알고리즘을 사용합니다. 아래 옵션은 군집 분석 모듈 안에서만 적용됩니다.

```powershell
.\.venv\Scripts\python.exe -B .\group_analysis\run.py --mode activity --stability combined --run-name group_activity_combined_01
.\.venv\Scripts\python.exe -B .\group_analysis\evaluate_stability.py --run-name group_activity_stability_comparison
```

`--stability`는 `activity`(기존), `partial`, `hysteresis`, `combined` 중 하나입니다. 기본 MAP 표현은 Hull이며 `--display ellipse`와 `--display grid`도 사용할 수 있습니다. 색과 라벨은 확정, 임시 유지, 미확정 후보를 구분합니다. 개인과 불확실 관측점은 별도로 남깁니다.

- **부분 판정**은 직전까지 확정됐던 군집을 현재 후보와 일대일 Jaccard로 연결한 뒤, 관련 군집 사이의 새로운 독립 증거를 확인합니다. 제3 후보의 관계가 미확정이면 전체 코트 상태는 그대로 보류하고 독립 증거를 확인한 기존 군집만 확정으로 표시합니다. 병합·분리 형태의 구성원 중첩이나 명시적 교류·영역 중첩에 따른 통합 증거는 관련 군집의 재검토 신호입니다. 상대 후보와 비교할 수 없는 구간에서 관계 증거를 생성하지 않습니다. 신규 후보는 전체 후보의 관계와 생성 기준이 충족되기까지 임시 이름으로만 표시합니다.
- **히스테리시스**는 `activity_stability_settings.json`의 `birth_grouped_fraction` 0.65를 생성 기준으로 쓰고, 이미 확인된 같은 배치의 후보가 같은 이름으로 모두 연결될 때에만 `retain_grouped_fraction` 0.55를 전체 판정 유지에 사용합니다. 부분 판정에서 기존 짝을 유지할 때는 해당 짝에 속한 적격 ID의 비율을 확인합니다. 낮은 유지 기준은 분리·병합의 증거를 통과시키거나 신규 후보를 생성하는 데 사용하지 않습니다. 멤버십 유지 증거가 연속 4초 부족하면 임시 군집 ID가 만료됩니다. 연속 검증 중인 분리·병합 제안이 있는 동안 관련 ID의 만료를 유예합니다. 이때 ID는 임시 상태로 표시하고, 제안이 철회되면 이전부터 누적된 유지 조건 미달 시간을 적용합니다. 기존의 최소 관측 인원 부족 소멸 규칙도 함께 적용됩니다.
- **관측 보존**은 매 프레임에 검사합니다. 이미 알려진 군집의 실제 현재 관측을 먼저 배정하고, 나머지만 미확정 후보, 개인, 불확실 관측으로 나눕니다. 후보 표기 번호는 갱신에서의 인덱스이며 글로벌 군집 ID가 아닙니다. 후보의 격자는 현재 측정 셀만 사용합니다. 카메라 동기화가 미검증이면 기존 동일 카메라 조건을 사용하고, 원본 Global ID와 추적 좌표는 그대로 읽습니다.

비교 실행은 619프레임에 대한 `real_frames.csv`, `real_windows.csv`, `real_metrics.csv`, `real_events.csv`와 합성 8개 시나리오의 `synthetic_metrics.csv`, `synthetic_events.csv`를 저장합니다. `maintenance_evidence`에는 기존 군집에 연결된 후보·관계 상태, 통합 재검토 대상, 소속률을 기록합니다. 국소 확정 비율은 전체 상태가 보류이면서 확정 군집을 하나 이상 표시한 프레임의 비율입니다. 전체 프레임 대비와 보류 프레임 대비를 모두 기록합니다.

합성 평가는 10초 이후의 관측을 기준으로 합니다. Pairwise 및 군집 수 평가는 국소 확정까지 포함하고 임시 유지·후보는 제외합니다. ID 전환은 정답 소속이 유지된 연속 관측에 대해 집계합니다. 분리 19초, 병합 46초의 전환 시나리오에서 각 정답 이후의 첫 일치 이벤트로 지연을 측정합니다. 이 첫 이벤트 이외의 분리·병합은 허위 이벤트로 집계합니다. 생성·소멸 이벤트는 워밍업도 포함한 전체 구간의 기록입니다. 실제 입력의 정답 정확도와 허위 이벤트는 산출하지 않습니다.

`four_policy_comparison.mp4`는 네 가지 모드의 같은 시각을 한 화면에 표시합니다. `combined_activity_map.mp4`는 결합 모드이며 `activity_stability_timeline.png`에서 13.95초와 14.95초의 전환을 볼 수 있습니다.
