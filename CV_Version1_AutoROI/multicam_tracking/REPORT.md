# 원인 분석·구현·비교 결과 — 2026-12-06

기존 코드와 결과를 원래 폴더에 보존하고 별도 로컬 `feat/multicam-global-id` 작업 트리에서 구현했다. 원격 main `8336cb5`와 group-analysis `fd9abb9`를 충돌 없이 병합했다. 원격 Push는 하지 않았다.

## 파이프라인 확인

`main.py`의 YOLO/ByteTrack → raw_tracks.csv → calibration/Homography 및 improved_tracks.transform → world_tracks → combine/RTS/overlap recovery → final_tracks.csv와 Global ID mapping → activity_analysis와 group_analysis 순서다. 새 모듈은 검출·보정을 재실행하지 않고 world_tracks 이후의 ID 통합을 비교한다. 기존 활동 모듈의 baseline_bridge는 고정 group snapshot을 읽으며, 최신 group_analysis도 별도 CLI로 함께 검증했다.

## 기존 문제: 확인된 사실과 추정

| 항목 | 코드·데이터에서 확인한 사실 | 남은 추정/검증 필요 |
|---|---|---|
| 시간 동기화 | 실제 두 입력의 저장 sync.verified_by_event가 false다. 기존 improved_map은 경고 후 combine을 진행한다. | test_last 오디오 창별 -0.315125/-0.316625초는 안정적이나 실제 동시 사건 라벨이 없다. 오디오·포즈 검토를 실제 시간 정답으로 올리지 않았다. |
| 좌표 오차 | transform은 J의 norm을 scalar uncertainty로 축약한다. version1 보정 기록에는 약 0.70/2.08m 정합 검사값이 있다. | 이 값은 독립 위치 정답이 아니다. 1.2m gate에서 동일 관측을 놓칠 가능성은 있지만 실제 오매칭률은 알 수 없다. |
| Global ID 중복 | combine의 used 집합은 한 chain을 트랙 전체에서 한 다른-camera chain에 연결한다. | stitch로 복구하지 못한 후속 fragment가 다른 Global ID로 남을 수 있다. 실제 동일 인물 라벨이 필요하다. |
| 오병합 | 근접 거리·HSV·누적 votes를 사용하며 같은 팀 유니폼의 구분 근거가 약할 수 있다. | 실제 오병합이 어느 프레임에서 발생했는지는 정답 없이 확정하지 않았다. |
| 카메라 전환 | handoff는 짧은 gap과 소유 경계 근처의 제한된 조건에서만 연결한다. | 긴 가림/경계 밖 전환은 단절될 수 있다. |
| 가림/누락 | 최신 main은 RTS와 overlap recovery로 occluded_overlap을 기록한다. activity reader는 이를 measured에서 제외한다. | 공유 좌표·미래 방향이 실제 동일 인물을 보장하지 않는다. |
| Local ID 단절 | 저장 raw CSV에 다수 Local ID가 있고 original stitch는 short/long gap별 HSV·운동 조건을 사용한다. | Local ID 수는 실제 사람 수나 ID Switch 횟수가 아니다. |
| 해상도 차이 | 같은 1920×1080이어도 Wide crop은 더 작다. OSNet 추출에서 작은 crop이 제외된다. | 같은 외형의 실제 재식별 성능 저하는 정답 평가가 필요하다. |
| 기존 비용 | 고정 거리 gate와 HSV histogram을 사용하고 HSV는 track 전체 샘플로 집계된다. | 새로운 방식이 항상 더 정확하다는 가정은 하지 않았다. |

## 합성 정답 기반 비교

9가지 상황을 3개 난수 시드로 실행한 27개 labelled 시나리오의 조건별 평균이다. 서로 가까운 사람·교차·같은 유니폼·가림·handoff·Local ID churn·시간/좌표 오차·birth spam을 포함한다.

| 조건 | 평균 IDF1 | ID Switch 합계 |
|---|---:|---:|
| Baseline | 0.8093 | 40 |
| A | 0.8093 | 40 |
| B | 0.9521 | 8 |
| C | 0.8093 | 40 |
| D | 0.9521 | 8 |

이번 합성의 provenance 기준 오병합률 최대값은 0이다. 이는 실제 영상 오병합률 0을 뜻하지 않는다. B와 D가 같고 A/C의 독립 개선이 관찰되지 않아 복잡한 D가 항상 유리하다는 근거로 쓰지 않는다.

## 실제 영상: 관측 통계

실제 정답이 없어 중복률·오병합률·ID Switch·IDF1·실제 인원 오차·좌표 정확도는 null이다. 아래의 ID 수, 보이는 ID 평균, 출력 공백은 정답 지표가 아니다. 모든 조건은 같은 raw 검출과 ROI 표시 정책을 사용한다.

| 입력 | 조건 | 할당 ID | 평균 표시 ID | 출력 공백 | 추적 단계 초 |
|---|---|---:|---:|---:|---:|
| test_last | Baseline | 7 | 1.844 | 37 | 0.192 |
| test_last | A | 7 | 1.844 | 37 | 0.235 |
| test_last | B | 15 | 2.110 | 36 | 0.463 |
| test_last | C | 7 | 1.844 | 37 | 0.208 |
| test_last | D | 14 | 2.110 | 37 | 0.493 |
| version1 | Baseline | 57 | 19.256 | 99 | 2.358 |
| version1 | A | 54 | 19.206 | 98 | 5.897 |
| version1 | B | 100 | 19.577 | 116 | 7.932 |
| version1 | C | 57 | 19.256 | 99 | 2.535 |
| version1 | D | 100 | 19.577 | 116 | 8.807 |
| test_last_bounded | Baseline | 7 | 1.844 | 37 | 0.191 |
| test_last_bounded | A | 7 | 1.844 | 37 | 0.238 |
| test_last_bounded | B | 11 | 1.854 | 35 | 0.290 |
| test_last_bounded | C | 7 | 1.844 | 37 | 0.209 |
| test_last_bounded | D | 11 | 1.854 | 35 | 0.674 |

test_last는 616프레임·20fps, crowded version1은 613프레임·20fps다. 두 기본 실제 실험에서는 미검증 동기화 때문에 B/D의 카메라 병합이 차단된다. source ID 단절과 새로운 필터의 모순 처리 때문에 기존 offline 복구보다 더 많은 ID가 남는다. 이 결과를 개선 성공으로 주장하지 않으며 B/D를 기존 기본 실행에 적용하지 않았다.

test_last_bounded는 50ms 시간 불확실성을 가정한 명시적 보조 실험이다. 원래 verified_by_event=false는 유지한다. 이 보조 실험에서도 Baseline보다 ID 수가 적어진 것은 아니며 실제 정확도 개선을 확정할 수 없다.

## 위치 통합과 계산 비용

같은 bounded D에서 CI와 best 선택을 비교한 1142개 공통 출력의 위치 RMS 차이는 4.79e-15m다. 이번 관측 공분산에서는 CI가 사실상 더 나은 한쪽 관측을 선택해 차이가 거의 없었다. 이는 위치 정답 오차가 아니다.
추적 시간은 공통 CSV 로딩·YOLO·특징 추출·영상 렌더를 제외한 method 단계다. 기존 방식에는 offline stitch/RTS 비용이 포함된다. 실시간 전체 파이프라인 FPS로 해석하지 않는다. OSNet 공통 추출은 test_last 약 9.70초, version1 약 29.38초였으며 캐시 생성 시에 한 번 발생한다. 실제 환경·모델 해시는 feature JSON에 있다.

## 활동·군집 영향

두 실제 입력의 5조건 모두 기존 activity_analysis를 다시 실행했다. Baseline과 D는 최신 group_analysis의 combined 모드도 실행했다. 측정 행·Global ID mapping·프레임 수 검사에 통과했다.

| 입력 | 조건 | 분석 measured 행 | 유효 행 | 활동 관측 행 |
|---|---|---:|---:|---|
| test_last | Baseline | 1136 | 1136 | {'unknown': 1136} |
| test_last | A | 1136 | 1136 | {'unknown': 1136} |
| test_last | B | 1264 | 143 | {'unknown': 1264} |
| test_last | C | 1136 | 1136 | {'unknown': 1136} |
| test_last | D | 1264 | 143 | {'unknown': 1264} |
| version1 | Baseline | 11804 | 11766 | {'unknown': 7740, 'soccer': 4057, 'walking': 7} |
| version1 | A | 11773 | 11588 | {'unknown': 7800, 'soccer': 3966, 'walking': 7} |
| version1 | B | 11647 | 7743 | {'unknown': 11345, 'walking': 4, 'soccer': 298} |
| version1 | C | 11804 | 11768 | {'unknown': 7740, 'soccer': 4057, 'walking': 7} |
| version1 | D | 11647 | 7764 | {'unknown': 11345, 'walking': 4, 'soccer': 298} |

활동/군집 수의 변화는 ID 및 불확실성 처리의 영향이지 활동 정확도 개선의 증거가 아니다. Action·Activity·집단 임계값은 바꾸지 않았다. 모든 source measured 행은 해당 분석의 people.csv에 보존했고, 후보·rejected·보간은 측정으로 승격하지 않았다.

## 검증과 결과 위치

최종 테스트: **117 passed, 8 subtests passed**. 새 추적기 26개 테스트와 기존 사람 파이프라인·활동·군집 테스트를 함께 실행했다. 새 모듈 Ruff check/format도 통과했다. 최종 H.264 비교 영상 6개와 군집 지도 영상 4개를 끝까지 디코딩했고 프레임 수가 일치했다. 입력 CSV 해시, mapping 일관성, frame/global_id 유일성, B/D의 모든 source assignment 보존과 동일 카메라 동시 관측 배제도 검사했다.

이번 PC 결과 루트: `C:\Users\topye\OneDrive\바탕 화면\cv-team-project\outputs\global_id_improvement_20261206`

- `test_last_release/videos/camera_comparison_h264.mp4`: 두 원본 + 기존/D MAP
- `version1_release/videos/camera_comparison_h264.mp4`: 혼잡한 입력 비교
- `*_release/videos/five_methods_h264.mp4`: Baseline/A/B/C/D 동시 비교
- `reports/real_observations.csv`, `synthetic_release/metrics.csv`: 비교표
- `reports/*png`, `reports/*svg`: 지표·인원 관측 시간 그래프
- `reports/failure_cases.csv`: 최대 출력 인원 차이 프레임; 오류 정답 라벨은 아님
- `validation.json`, `tests_final.log`, `release_stages.json`: 전체 검증과 재현 명령
- `*_activity_*`, `*_groups_*`: 기존 활동/군집 재실행 결과

실제 공통 사건 라벨, 관측별 사람 ID, 가림/전환 라벨과 독립 지면 점을 확보한 뒤 evaluate_labels.py로 평가해야 실제 중복·오병합·ID Switch·위치 오차 개선을 판정할 수 있다. 현재 기본 방식의 전면 교체를 권하지 않는다.
