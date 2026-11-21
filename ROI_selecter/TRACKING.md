# 검출 누락을 보완하는 공간 추적

## 실행과 결과 보존

프로젝트 루트에서 기존 파일의 보완 모드를 실행합니다.

```powershell
python ROI_selecter/roi_yolo_merge.py --enhanced --no-preview

# 먼저 짧은 구간 확인
python ROI_selecter/roi_yolo_merge.py --enhanced --no-preview --max-frames 120

# 동일한 새 파이프라인을 직접 실행하고 화면 보기
python ROI_selecter/roi_tracking.py --preview
```

매번 `outputs/roi_tracking_runs/{한국시간}_{임의문자}/`를 새로 만듭니다.
`combined_detection.mp4`, `outputs/roi_analysis/`와 기존 검출 CSV를 덮어쓰지 않습니다.
`--run-dir`(기존 진입점), `--output-dir`(직접 실행)로 이름을 정할 수 있으나 이미 존재하면 거부합니다.
기본 실행도 보완 모드입니다. `--enhanced`는 같은 동작을 명시하는 호환 플래그입니다.
종전 출력 경로를 사용하는 실행은 **`--legacy`를 명시한 경우에만** 동작하며 그 경로를 덮어쓸 수 있습니다.

모델 추론 없이 기존 CSV로 추적만 비교할 수도 있습니다.

```powershell
python ROI_selecter/roi_tracking.py --detections-csv outputs/roi_analysis/detections.csv
```

CSV 재생은 이미 제거된 낮은 신뢰도·ROI 밖 후보를 복원하지 못합니다. 새 실행의
`raw_candidates.csv`를 재생하면 그 실행에서 보존한 낮은 신뢰도 후보까지 사용할 수 있습니다.
프레임 번호·시각은 원본 영상 기준입니다. 검출 없는 프레임도 한 번씩 처리합니다.

## 추적 구조와 상태

사람 검출을 원본 좌표로 병합하고, **모든 구역을 함께 처리하는 하나의 ByteTrack**을 유지합니다.
그 위의 `SpatialTracker`가 최근 실제 박스·발 위치, 속도·방향, 마지막 실제 관측 영상 시각,
소속 구역을 관리합니다. `track_id`는 이 관리층의 공개 ID, `byte_track_id`는 ByteTrack 내부 ID입니다.
재연결로 ByteTrack ID가 바뀌어도 명확한 경우에는 공개 ID를 유지합니다.

| CSV 상태 | 의미 | 화면 |
|---|---|---|
| `observed` | 실제 후보를 사람 ID에 연결함 | 초록 실선 |
| `temporarily_unobserved` | 누락됐지만 보존 기간 안이고 연결이 모호하지 않음 | 초기 예측 기간에만 자홍 점선 |
| `uncertain` | 연결 경쟁, 약한 신규 후보, 재연결 대기 종료, 미관측 만료 등 | 실제 검출은 황색 `ID ?`; 미관측 ID는 숨김 |
| `exited` | 지정한 실제 출입선을 내부→외부 방향으로 관측·확인함 | 해당 관측을 기록하고 ID 종료 |

`is_observed`가 실제 모델 관측 여부입니다. `is_prediction`과 `position_source`로 예측과 마지막
실제 위치를 구분합니다. 예측 표시 기간이 끝나면 박스를 숨기고 마지막 실제 위치만 CSV에 남깁니다.
예측값을 실제 관측 위치에 덮어쓰거나 속도·ByteTrack에 다시 입력하지 않습니다.

모호한 교차에서는 ID를 비우고 가능한 ID들을 `candidate_ids`에 기록합니다. 기존 두 ID는
불확실 상태로 기다리며 중복 예측을 그리지 않습니다. 충분히 분리돼 조건이 명확해지면 재연결을
시도합니다. 명확한 연속 ByteTrack 연결은 위치·IoU와 다른 현재 관측의 경쟁을 확인한 후 먼저
보호해, 오래된 미관측 후보가 현재 추적 중인 사람을 흔들지 않게 합니다.

영상 첫 프레임부터 내부에 있는 사람도 다른 신규 관측과 똑같이 등록합니다.
트랙을 먼저 관측해야 등록하는 조건은 없습니다. 다만 약한 신규 후보는 설정한 신규 ID 신뢰도를
넘기 전까지 ID 없이 표시하며, 이미 등록된 사람은 낮은 신뢰도 후보로도 연결을 유지할 수 있습니다.

## 시간과 임계값 설정

기본값은 `tracking_config.json`입니다. 사용자 JSON에는 바꿀 항목만 넣을 수 있습니다.

```powershell
python ROI_selecter/roi_tracking.py --config my_tracking_settings.json
python ROI_selecter/roi_yolo_merge.py --enhanced --tracking-config my_tracking_settings.json --no-preview
```

| 설정 | 기본값 | 이유 |
|---|---:|---|
| `candidate_conf`, `byte_low` | 0.08 | 기존 0.15 선제 필터가 ByteTrack의 0.10~0.15 후보까지 제거하던 문제 보완 |
| `reported_conf` | 0.15 | 후보 수 증가가 검출 성공 수 증가로 오해되지 않도록 보고 기준 분리 |
| `byte_high`, `byte_new`, `new_identity_conf` | 0.25 | 약한 후보로 신규 ID가 무분별하게 생기는 것을 억제 |
| `nms_iou`, `byte_match`, `byte_fuse_score` | 0.5, 0.8, true | 종전 병합·ByteTrack 기본 조건 유지 |
| `byte_buffer_sec` | 2초 | 원본 FPS에 맞춰 ByteTrack 보존 프레임 수 계산 |
| `prediction_sec` | 0.5초 | 짧은 깜빡임만 가려 장시간 허위 박스를 피함 |
| `reconnect_sec` | 2초 | 이 시간까지만 같은 ID로 재연결 시도 |
| `interior_timeout_sec` | 4초 | 내부 누락을 즉시 퇴장으로 간주하지 않고 상황을 더 보존 |
| `track_timeout_sec` | 2초 | 이동·출입 가능성이 높은 트랙은 더 짧게 보존 |
| `roi_margin_px` | 8px | 발 좌표의 경계 흔들림 후보를 추적 전에 버리지 않음 |
| `region_margin_px`, `region_confirm_frames` | 8px, 3회 | 현재 구역을 충분히 벗어나고 새 구역 내부에 연속 관측돼야 소속 변경 |
| `context_pixels` | 48px | 경계에 서 있는 사람의 상체가 지면 마스크에 잘리지 않게 원본 여유 영역 분석 |
| `distance_base_px`, `speed_heights_per_sec` | 8px, 초당 키 3배 | 원근에 따라 박스 높이로 이동 거리 허용 범위를 조정 |
| `max_size_ratio` | 2.2 | 크기가 크게 다른 박스를 억지로 연결하지 않음 |
| `max_match_cost`, `ambiguity_margin` | 0.85, 0.12 | 시간·거리·방향·크기 비용과 경쟁 후보의 차이로 보수적 연결 |
| `continuity_iou`, `continuity_position_heights` | 0.3, 키의 0.35배 | 명확한 연속 ByteTrack 연결을 보호하는 추가 조건 |
| `byte_hint_bonus`, `velocity_alpha` | 0.10, 0.5 | ByteTrack은 단서로 사용하고 실제 관측 속도는 평활화 |
| `exit_margin_px`, `exit_confirm_frames` | 2px, 2회 | 출입선 통과와 외부 방향 연속 관측을 확인 |
| `exit_endpoint_tolerance_px` | 8px | 지정한 유한 출입선 끝의 작은 흔들림 여유 |
| `exit_observation_band_px` | 32px | 출입선이 운동장 ROI 밖에 있어도 양쪽 통과 관측을 확보 |

거리·속도·여유 폭은 **원본 픽셀 좌표**입니다. 미터 속도를 추정하는 기능이 아닙니다.
방향은 충분한 이동이 있을 때만 비용에 반영합니다. 기준은 `direction_min_speed_heights_sec`,
`direction_min_displacement_px`에 있습니다. 해상도·확대 배율·공 신뢰도 역시 이 설정 파일에서 관리합니다.

시간 조건은 `prediction_sec <= reconnect_sec <= 각 timeout`을 검증합니다.
기본값에서 0.5초가 지나면 예측을 숨기고, 2초가 지나면 ID 연결 가능성은 불확실로 전환합니다.
내부 인원은 최대 4초까지 기록을 보존하고, 만료 시 `uncertain / missing_timeout / retained=False`를
한 번 남긴 뒤 메모리에서 제거합니다. 미관측을 무한히 쌓거나, 만료를 퇴장으로 바꾸지 않습니다.

## 실제 출입 경계 지정

축구장·트랙·농구장 **소속 변경선**과 영상에서 실제로 사람이 떠나는 **출입선**은 별도입니다.
출입선은 원본 프레임에서 직접 지정합니다.

```powershell
python ROI_selecter/select_exit_boundaries.py

# 저장한 출입선을 사용해서 비교 실행
python ROI_selecter/roi_tracking.py --exits exit_boundaries.json
```

1. 실제 출입선의 두 끝점을 클릭합니다.
2. 해당 선의 **내부 쪽**에 점을 하나 더 클릭합니다.
3. **A / Enter**로 출입선 하나를 등록합니다. 여러 선을 추가할 수 있습니다.
4. **S**로 저장합니다. **Z**는 취소, **R**은 전체 초기화, **Esc**는 저장 없이 종료합니다.

JSON은 영상 해상도와 SHA-256을 포함해 다른 영상의 선이 섞이는 것을 막습니다.
편집하면 이전 JSON을 `.bak.*`로 백업합니다. 원본 좌표로 저장하므로 화면 축소와 관계없이 재사용합니다.

출입은 내부에서 외부 방향으로 **유한 선분**을 넘어선 실제 관측과 연속 확인이 있어야 합니다.
천천히 선을 넘어도 마지막 내부 관측점을 보존해서 통과를 확인합니다. 근처에서 사라졌다는
이유나 예측 박스가 선을 넘었다는 이유로 퇴장시키지 않습니다. 영상 맨 끝에서는 밖의 관측이
불가능할 수 있으므로 관측 가능한 실제 통과 지점을 지정해야 하며, 확인 불가능한 경우는
불확실로 남깁니다. 외부에서 처음 보인 미등록 사람도 통과 증거 없이 `exited`라고 단정하지 않습니다.
지정된 출입선 양쪽에는 별도의 좁은 관측 띠를 추가합니다. 이 띠는 운동장 소속 ROI를 바꾸지 않으며,
운동장 ROI 밖의 통과가 기존 필터에서 사라져 퇴장을 확인하지 못하는 문제를 방지합니다.

출입선 파일이 없으면 경계는 0개입니다. 이 경우 실제 퇴장 확인을 비활성화하고 누락은 불확실로
만료합니다. 임의로 ROI 바깥선을 출입선으로 대신 쓰지 않습니다.

## 결과와 평가

| 파일 | 내용 |
|---|---|
| `raw_candidates.csv` | 실제 모델 후보, 원본 좌표·신뢰도 보존. 예측 없음 |
| `baseline_detections.csv`, `baseline.mp4` | 엄격한 ROI/0.15와 기존 통합 ByteTrack 비교 결과 |
| `enhanced_tracks.csv`, `enhanced.mp4` | 실제·예측·미관측·불확실·퇴장 기록 및 보완 화면 |
| `comparison.mp4` | 왼쪽 기존, 오른쪽 보완 |
| `frame_counts.csv` | `observed`, `weak_observations`, `missing_retained`, `predicted_displayed`, `uncertain_observations` |
| `track_events.csv` | 등록·재연결·소속 변경·확인된 퇴장·미관측 만료 |
| `settings.json`, `regions.json`, `exit_boundaries.json` | 해당 실행의 설정 사본 |
| `summary.json`, `REPORT.md` | 통계, 원본 파일 해시 보존 여부, 변경 이유와 한계 |

화면의 `Observed`는 보고 신뢰도 이상인 실제 후보, `Weak`는 그보다 낮은 실제 후보입니다.
`Missing held`는 마지막 관측을 보존 중인 사람 수이며 **현재 보이는 사람 수에 더해서 실제 인원으로
단정하면 안 됩니다**. 모호한 상태에서는 같은 사람의 기록이 겹칠 가능성이 있습니다.
`Predicted`는 표시 중인 예측 수이고, 실제 관측/검출 성공 수에 합치지 않습니다.

검출 평가용 통계는 `is_observed=True`이고 `reportable_detection=True`인 행만 사용합니다.
예측·미관측·마지막 위치 행을 precision/recall이나 검출 성공 수에 넣지 않습니다.
정답 박스·정답 ID가 없으므로 실영상의 precision/recall과 실제 ID switch는 `null`입니다.
ID 부여 비율·재연결 이벤트·ID 수는 참고 지표이며 정확도 향상을 증명하지 않습니다.
원검출의 오검출도 예측 표시 기간 동안 짧게 유지될 수 있습니다. 예측 표시가 존재한다는 사실은
해당 위치에 실제 사람이 있다는 추가 증거가 아닙니다.

## 검증과 한계

```powershell
python -m unittest discover -s tests -p test_spatial_tracking.py -v
python -m unittest discover -s tests -p test_roi_analysis.py -v
```

검증에는 짧은 누락과 속도 예측, 표시 종료 후 재등장, 바뀐 ByteTrack ID 연결, 사람 교차에서
불확실 처리와 분리 후 연결, 오래된 미관측 후보와 현재 관측의 경쟁, 구역 경계 흔들림,
축구장→트랙→농구장 이동, 천천히 실제 출입선 통과, 내부 초기 등록, 미관측 시간 만료,
낮은 신뢰도 ByteTrack 유지, 출입선 파일 저장·영상 불일치 거부, FPS에 따른 시간 조건,
별도 파일 보존과 예측의 검출 통계 제외가 포함됩니다.

밀집·가림에서 항상 같은 ID를 보장하지 않습니다. 의복·얼굴 기반 ReID를 추가하지 않았으며,
픽셀 이동·방향·크기와 ByteTrack 단서를 사용합니다. 긴 누락, 급격한 방향/크기 변화, 가려진
곡선 경로는 연결이 거부될 수 있습니다. 직접 내부 구역 사이를 재연결할 때는 트랙을 지나는
직선 경로가 가능한지 확인하므로, 경로가 보이지 않는 경우에도 보수적으로 불확실로 남길 수 있습니다.
ROI와 출입선은 고정 카메라 기준이며 팬·줌·장면 전환에는 별도 보정이 필요합니다.
