# 멀티카메라 Global ID 개선 실험

기존 YOLO·ByteTrack 검출 CSV와 운동장 좌표 보정을 입력으로 사용하는 선택적 후처리 모듈이다. 기존 `src/improved_map.py`의 기본 동작과 과거 결과를 보존한다. 이 모듈은 검출기를 다시 학습하거나 카메라 보정을 대신하지 않는다.

2026-12-06 작업은 별도 로컬 브랜치 `feat/multicam-global-id`에서 진행했다. 출발 커밋은 `64fcc75`, 병합한 원격 main은 `8336cb5`, 최신 group-analysis는 `fd9abb9`다. 원래 작업 폴더와 원격 브랜치는 수정하지 않았다. 결과의 실제 해석은 [REPORT.md](REPORT.md), 기술 선택과 실패 조건은 [DECISIONS.md](DECISIONS.md), 외부 소스 검토는 [SOURCES.md](SOURCES.md)를 따른다.

## 실행 환경

검증한 추적·활동·군집 환경은 Python 3.12.10, NumPy/SciPy/OpenCV다. OSNet 특징 추출과 Matplotlib 그림은 기존 Python 3.14.6/PyTorch 2.15 CPU 환경에서 실행했다. 핵심 모듈은 Python 3.11 이상 문법이며 3.11 실제 실행은 검증하지 않았다. 기존 루트 pyproject의 Python 3.14 환경과 독립적으로 사용할 수 있다.

```powershell
# CV_Version1_AutoROI 디렉터리에서 실행한다.
python -m pip install -r multicam_tracking/requirements.txt
python -m pytest multicam_tracking/tests -q
python -m multicam_tracking.scenarios --out runs/global_id_synthetic_new
```

OSNet은 선택한 `osnet_x0_25` 아키텍처 한 파일만 MIT 라이선스와 함께 포함했다. 모델이나 전체 Torchreid 패키지를 자동 다운로드하지 않는다. [공식 모델 목록](https://github.com/KaiyangZhou/deep-person-reid/blob/f8cd150fdf77e8d9e1ed143b7f308c2c609ded50/docs/MODEL_ZOO.md)의 Market1501 가중치를 별도로 준비한다. ImageNet 전용 분류 가중치나 무작위 가중치를 재식별 모델인 것처럼 사용하지 않는다.

## 입력 manifest

아래 경로는 manifest 파일 위치를 기준으로 해석한다. `source`에는 기존 `map/`과 `world_tracks/` 결과가, `detections`에는 카메라별 원본 검출 CSV와 metadata가 있어야 한다. 새 영상은 기존 AutoROI·보정·사람 검출 단계로 이 구조를 먼저 만든다.

```json
{
  "name": "new_pair",
  "source": "detections/final",
  "detections": "detections",
  "cameras": ["wide", "zoom"],
  "features": "features.npz",
  "calibration_std_m": {"wide": 0.55, "zoom": 0.35},
  "ownership_buffer_m": 0.5,
  "sync": {"status": "unknown", "sigma_s": null, "allow_bounded_estimate": false}
}
```

보정 표준편차는 기존 설정과 맞춘 가정값이며 측량한 정확도가 아니다. 실제 검증점이 있으면 그 잔차와 카메라별 근거로 갱신해야 한다. `frame_registration`에 프레임별 current-pixel → reference-pixel 변환 JSON을 선택적으로 줄 수 있다. 이 경우 공분산도 같은 변환으로 계산한다. `videos` 사전으로 metadata의 낡은 원본 경로를 명시적으로 대체할 수 있다.

```powershell
python -m multicam_tracking.extract_features --manifest runs/new_pair.json `
  --weights models/osnet_x0_25_market1501.pth --out runs/features_new.npz
python -m multicam_tracking.run --manifest runs/new_pair.json --out runs/global_id_new --render
```

이미 있는 실험 디렉터리에는 쓰지 않고 종료한다. features 파일을 만든 후 manifest의 `features`를 해당 경로로 맞춘다. C/D 비교에서는 실제 특징 캐시가 필요하며 누락된 경우 무작위 특징으로 대체하지 않는다. 추출은 10프레임마다, confidence≥0.3, 높이≥28px·너비≥8px·최소 선명도 조건을 충족한 crop만 사용한다. 최근 0.5초 이내의 과거 특징만 조회한다. 작은 Wide 객체에는 특징이 없을 수 있으며 이 경우 HSV 또는 운동 정보만 사용한다.

## 시간 검증

새 추적기는 `unknown` 시간축에서 카메라 간 병합을 차단한다. 기존 Baseline/A/C는 통제 비교를 위해 기존 통합 정책을 유지하므로 그 미검증 결과를 검증된 동일 인물 판정으로 해석하지 않는다.

공통 사건을 직접 확인한 CSV를 준비하면 아래 도구로 시간축을 검증하고 실제 영상 해시와 묶을 수 있다.

```text
event_id,wide_s,zoom_s,uncertainty_s
event_a,<Wide 원본 초>,<Zoom 원본 초>,<표시 오차 초>
event_b,<Wide 원본 초>,<Zoom 원본 초>,<표시 오차 초>
```

```powershell
python -m multicam_tracking.verify_sync --events events.csv --wide wide.mp4 `
  --zoom zoom.mp4 --out sync_verified_new.json
```

manifest에 `sync_proof` 경로를 넣으면 해당 영상 해시를 검사하고 원래 로컬 timestamp부터 시간축을 다시 만든다. 5초 이상 떨어진 두 사건부터 드리프트를 추정한다. 검증 잔차, 불확실성 또는 clock scale 조건을 만족하지 않으면 `verified`로 진행하지 않는다. 사건을 잘못 짝지은 경우에는 이 검사도 동일성을 보장할 수 없으므로 사건 이름과 근거 이미지를 보존해야 한다.

`bounded_estimate`와 `allow_bounded_estimate=true`는 별도의 조건부 실험이다. sigma≤80ms일 때만 카메라 병합을 허용하고 모든 병합을 provisional로 기록한다. 이번 test_last 보조 실험의 50ms는 오디오·포즈 검토 후 둔 가정이며 공통 사건으로 인증한 오차 상한이 아니다. 기본 실행을 이 모드로 바꾸지 않았다.

## 다섯 조건

| 조건 | 기존 방식에서 달라지는 부분 |
|---|---|
| Baseline | 최신 main의 combine, RTS 및 overlap recovery |
| A | Baseline의 카메라 간 고정 거리 비용을 mapped covariance/마할라노비스 비용으로 변경 |
| B | 지속 Global ID·반복 연결 증거·명시적 lifecycle; 유클리드 비용과 기존 HSV 보조, best 관측 선택 |
| C | Baseline의 외형 보조 비용에 실제 OSNet cosine distance 추가 |
| D | 지속 Global ID + 공분산 비용 + OSNet 보조 + covariance intersection |

Baseline/A/C의 같은 카메라 stitch와 offline 복구는 그대로 유지한다. B/D는 과거 관측 기반 필터를 사용하며, 확정한 alias union은 CSV 생성 시 이전 관측에도 적용한다. 완전 실시간 causal benchmark라고 주장하지 않는다. 모든 조건은 같은 검출, 영상 구간, 출력 fps와 ROI 표시 정책을 사용한다. 카메라 소유 구역 밖 관측도 입력 감사·ID 연결 근거로 보존하며, 표시에서 빠진 이유는 `ownership_excluded`로 남긴다.

D의 위치 통합만 비교하려면 manifest의 `fusion`을 `best`로 바꾸어 같은 D를 다시 실행한다. CI는 두 카메라의 보정 오차가 독립이라는 가정을 피하며, 같은 공분산의 반복 관측을 독립 측정처럼 절반으로 줄이지 않는다. CI와 best의 차이는 실제 위치 오차가 아니다.

## 출력과 분석 연동

각 조건에 기존 형식의 `map/final_tracks.csv`, 보정·맵 설정과 `global_id_mapping.json`을 쓴다. 원본 Local ID 재사용이나 기존 overlap recovery로 정적 mapping이 성립하지 않는 경우 명시적인 시간 구간 alias를 만들며 원래 key를 보존한다. 정답 사람 ID를 새로 만들어낸다는 뜻은 아니다.

- `observation_audit.csv`: 입력 프레임·원천 key·구간 key·2×2 공분산
- `merged/local_id_assignments.csv`: 모든 사용한 관측의 프레임별 연결; rejected 관측도 기록
- `merged/id_match_log.csv`: birth, candidate, merge, ambiguity, 시간 차단, outlier, 종료, ROI 사유
- `merged/ambiguous_matches.csv`: 기존 분석 reader가 읽을 수 있는 모호 쌍
- `merged/duplicate_tracks.csv`: 통합에 참여한 관측
- `metrics.json`, `comparison.json`: 실제 정답 지표는 미제공 시 null, 관측 통계와 추적 단계 시간은 별도
- `videos/five_methods.mp4`: 다섯 조건의 같은 시점 MAP
- `videos/camera_comparison.mp4`: 두 원본과 Baseline/D MAP

```powershell
python activity_analysis/run.py --source runs/global_id_new/D --variants D `
  --soccer-policy pitch-context --out runs/activity_new
python group_analysis/run.py --source runs/global_id_new/D --out runs/groups_new `
  --mode activity --stability combined
```

group_analysis에는 기존 기본값을 보존한 `--source`, `--out`만 추가했다. tentative/rejected/보간 관측을 measured로 바꾸지 않는다. 활동과 군집 임계값을 낮춰 개선 결과를 만들지 않는다.

## 실제 정답 평가

`frame,gt_id,x_m,y_m` 형식으로 평가 프레임의 모든 보이는 사람을 기록한다. 위치는 독립적으로 검증한 동일 미터 좌표계여야 한다. 수작업 영상 ID만 있고 지면 위치 정답이 없다면 이 위치 기반 평가를 실행해 실제 좌표 정확도라고 부르면 안 된다. 아래 도구는 프레임별 공간 매칭 후 전체 identity maximum-weight assignment로 IDF1을 계산하며 FP/FN을 포함한다.

```powershell
python -m multicam_tracking.evaluate_labels --tracks runs/global_id_new/D/map/final_tracks.csv `
  --truth labels.csv --out evaluation_new.json
```

오병합률에는 관측별 정답 ID가 필요하다. `local_id_assignments.csv`의 `truth_id`를 사람에 의해 판정한 관측 라벨로 채워 `--assignments`로 제공한다. 없으면 오병합률은 null이다. 트랙 출력이 가까워 보이는 비율이나 Global ID 수의 감소를 정확도로 대체하지 않는다.

## 가정과 비용

핵심 관리자는 N개 카메라를 처리하며 3카메라 테스트가 있다. 기존 Baseline·clock proof·분석·비교 영상은 Wide/Zoom 2카메라 인터페이스다. 다른 카메라 수에는 baseline adapter와 렌더링 구성을 추가해야 한다. 해상도·FPS·영상 길이는 metadata와 저장 timestamp를 사용한다. 고정 카메라의 동일 지면, 유효한 ROI/Homography, 같은 실제 촬영이라는 가정이 있다. 카메라가 움직이면 먼저 등록/안정화 정보가 필요하다. 입력·결과를 메모리에 보관하는 offline 구현이며 긴 영상의 메모리는 관측 수에 비례한다.
