# Soccer 판정 완화: 공 필수 조건과 경기 집단 수 분리

사용자 요청에 따라 version1 두 영상에 `pitch-context` 실험 설정을 적용했다. 기존 `strict` 설정과 이전 결과는 남겼다. 원천 사람 Global ID·좌표·기존 군집 모듈은 수정하지 않았다.

- [완화 설정의 원본 두 영상 + 맵](../runs/version1_soccer_final/review/version1_activity_review.mp4)
- [활동 지도](../runs/version1_soccer_final/review/version1_activity_map.png)
- [개인별 Action/Activity](../runs/version1_soccer_final/analysis/D/people.csv), [집단 후보](../runs/version1_soccer_final/analysis/D/groups.csv), [시간별 경기 수 가설](../runs/version1_soccer_final/analysis/D/timeline.csv)
- [트랙 걷기·달리기](../runs/version1_soccer_context/track_motion/track_actions.csv)

## 변경 전 조건

기존 soccer는 공간 집단이 먼저 만들어지고 최종 3명 이상이 남아야 했다. 새 구성원은 기본 3초 확인했다. 공간 집단 생성은 10초 창·0.5초 bin에서 최소 3초 관측, 최소 2초 공유 관측, 거리·개인 경로 겹침·공통 이웃으로 연결된 성분을 바탕으로 한다. 16m 근접 비율 55% 이상 또는 경로 IoU 0.2 이상, 거리 75분위 28m 이내라는 관계 조건이 있다. 초기 집단 coverage는 65%, 유지 시 55%이며 집단 간 분리·교류·반구장/전체 사용 근거도 요구한다.

그 집단 안에서 최근 10초간 **동일 공의 소유 후보 변경 2회 이상, 관련 소유 후보 2명 이상**이 있어야 soccer로 분류했다. 공은 `ground_validated=True`와 confidence >=0.5가 필요하고, 사람과 1.8m 이내, 최근접 경쟁 후보와 거리 차이 0.3m 이상, 후보 유지 0.3초 이상을 요구했다. 공 누락 중 이전 후보를 최대 0.6초 표시하지만 새 접촉 근거를 만들지는 않았다. 전체 집단 문맥은 3초 유지한다. 따라서 이번 영상은 집단 전체 판정 보류와 공 지면 미검증이라는 두 관문에서 막혔다.

정답 라벨이 없다는 것은 실제 정확도를 평가할 수 없다는 뜻이며, 규칙으로 soccer를 추정하지 못하는 원인은 아니었다.

## 새 조건

새 설정은 공을 **필수 조건에서 보조 근거로 변경**했다. 축구장 안의 기존 그래프 성분에서 신뢰 가능한 관측 3명 이상, 그중 관측 이력 3초 이상인 이동자 2명 이상, 현재 위치 범위의 대각선 길이 6m 이상, 성분의 구성원 관계가 2초 동안 이어지면 soccer 활동 **후보**를 붙인다. 초기 확인 중 0.3초를 초과해 근거가 끊기면 확인 시간을 다시 센다. 이미 유지된 후보는 짧은 손실 때 최대 3초 보존하지만 현재 관측되지 않은 사람을 그리거나 세지 않는다.

대기자만 모인 집단이나 작은 사이드라인 집합은 이 조건만으로 soccer가 되지 않는다. 같은 방향의 독립 러너 흐름은 별도 반례로 제외한다. 다만 반대 방향으로 뛰는 선수들을 방향 때문에 강제 분리하지 않는다. 기존 구성원이 잠깐 멈춰도 다른 구성원의 집단 이동 근거가 유지되면 soccer 문맥을 유지한다. 새로 접근하는 지속 직선 러너는 기존 구성원과 구분하는 진입 검증을 적용한다. 이 역시 휴리스틱이므로 새 선수의 진입이나 짧은 가림에서 오류가 있을 수 있다.

이 결과는 `activity=soccer`, `activity_status=context_candidate`, `group_state=context_candidate`로 기록한다. 공을 통한 반복 상호작용이 있으면 더 강한 근거로 사용한다. 공 없는 후보의 기본 근거 점수는 0.55이며 **보정된 확률이 아니다**. 축구장 위치와 집단 이동에 근거한 사용자 도메인 가정이므로, 다른 운동이나 함께 이동하는 집단을 축구로 오인할 가능성도 늘어난다. 정확도 개선으로 단정하지 않는다. 임계값은 `soccer_context_settings.json`에 있으며 최적값이라는 주장은 하지 않는다.

운동장 안에서 걷는 것은 `action=walking`으로 남기지만, 그것만으로 산책 활동이라고 판정하지 않는다. 집단 문맥이 잡히면 `activity=soccer`, 문맥이 부족하면 `activity=unknown`이다. 따라서 `action=stationary/running/walking`과 `activity=soccer`가 함께 존재할 수 있다.

## 한 집단인가 두 집단인가

공간 성분 수와 경기 집단 수를 분리했다. 여러 `pitch-*` 성분을 찾았다고 곧바로 여러 경기로 세지 않는다. 기존 관계 검증의 통합 근거가 있으면 합치고, 모든 성분 간 분리·낮은 경로 겹침·낮은 교류 근거가 있을 때만 여러 집단이라는 가설을 낸다. 관계가 미해결이면 `soccer_game_count`는 비워 두고 `soccer_game_count_status=one_or_multiple_games_unresolved`, 해당 관측 후보 범위의 최소·최대 성분 수를 별도 기록한다. 동시에 같은 원천 추적 구간을 두 후보에 배정하지 않는다.

기존 독립 관계의 핵심 분리 조건은 유지했다. 유효한 공동 관측, 3m 이상의 집단 영역 간 간격이 연속 5초 이상·유효 시간의 80% 이상, 영역 IoU <=0.12, 교류 비율 <=0.1 등을 요구한다. 미동기 카메라만으로 분리를 증명하지 않는다. 하지만 공간적 분리만으로 두 개의 실제 축구 경기임을 확정할 수는 없다. 같은 경기의 두 편이나 역할별 위치 차이일 수도 있어 출력은 계속 **경기 수 가설**이다. 한 성분 출력 역시 관측된 한 성분이라는 뜻이며 화면 밖의 다른 집단까지 없다고 단정하지 않는다.

version1의 613프레임에서는 지지되는 soccer 문맥 없음 100프레임, 관측 성분 하나 378프레임, 두 성분의 관계 미해결 86프레임, 공간 분리 근거가 있는 두 집단 가설 49프레임이었다. 이 숫자는 정답 라벨에 대한 집단 수 정확도가 아니다. 영상에서는 soccer 후보를 파랑, 성분 외곽을 점선, 경기 수를 `game hypothesis`로 표시한다.

## 실제 비교와 트랙

같은 12,635개 measured 관측에서 strict 설정은 soccer 0행이었고, 완화 설정은 soccer 후보 4,235행·보류 8,390행·걷기 10행이었다. 걷기 10행은 축구장 경계 밖의 기존 관측이다. 축구장 안의 단기 Action 분포는 바뀌지 않았다. 축구 활동 후보는 약 5.269초부터 표시된다. 원천 위치·Global ID와 measured 행 수는 보존했다. 후보 집단 ID의 변경은 7회이며, 실제 재식별 정답 없이 이를 ID 오류율이라고 부르지 않았다.

트랙에서는 사회적 집단을 만들지 않고 원천 `wide_*`/`zoom_*` tracklet별 이동만 분류한다. 현재 단기 속도 기준은 0.35m/s 미만 정지, 0.35–2.2m/s 걷기, 2.2m/s 이상 달리기다. 관측 초기·누락·급격한 점프는 보류한다. 정지자를 억지로 걷기/달리기에 넣지 않았다. 사용한 트랙 투영 관측에서 걷기 1,013행, 달리기 352행, 정지 167행, 보류 755행이었다. 이 역시 사람 수가 아닌 관측 행이다.

트랙 좌표는 기존 축구장 Homography를 확장한 미검증 추정이다. 따라서 속도와 걷기·달리기도 조건부 추정으로 기록하며, 지도에서는 채운 점 대신 빈 마름모를 유지한다. 걷기는 초록, 달리기는 주황이다. 농구장은 기존 시설 표시와 별도 관측을 유지하고 이번 변경에서 농구 활동 분류를 추가하지 않았다.

검증은 기존·신규 테스트 80개와 하위 검증 8개가 통과했다. 공 없는 축구 후보, 잠시 정지한 구성원, 반대 방향 이동, 독립 평행 러너, 대기 집단, 한/두 집단 관계, 중복 배정 방지, 초기 확인 중 관측 단절, 트랙 걷기·달리기·정지와 운동장 안 walking Action/Activity 분리를 포함한다. 실제 입력의 12,635행 좌표·Global ID 보존 및 한 프레임 내 집단 중복 배정 없음도 확인했다. 영상 613프레임·20fps의 처음·중간·마지막 구간을 디코딩해 검사했다.

## 실행

기존 strict 설정은 기본값으로 보존하고, 이번 결과는 아래 명령으로 선택했다. 이미 있는 폴더를 덮어쓰지 않으므로 재실행 시 새 출력 폴더를 지정한다. `--variants D`는 이전 strict 비교 결과를 보존한 채 완화 설정 D만 실행하는 옵션이다.

```powershell
.\.venv-activity\Scripts\python.exe CV_Version1_AutoROI/activity_analysis/run.py --source outputs/zoom_wide_detection/final --ball-csv CV_Version1_AutoROI/runs/version1_complete/context/ball_metric_candidates.csv --soccer-policy pitch-context --variants D --out CV_Version1_AutoROI/runs/soccer_new/analysis
.\.venv-activity\Scripts\python.exe CV_Version1_AutoROI/activity_analysis/track_motion.py --context CV_Version1_AutoROI/runs/version1_complete/context --out CV_Version1_AutoROI/runs/soccer_new/track_motion
.\.venv-activity\Scripts\python.exe CV_Version1_AutoROI/activity_analysis/paired_review.py --detections outputs/zoom_wide_detection --analysis CV_Version1_AutoROI/runs/soccer_new/analysis --context CV_Version1_AutoROI/runs/version1_complete/context --track-actions CV_Version1_AutoROI/runs/soccer_new/track_motion/track_actions.csv --out CV_Version1_AutoROI/runs/soccer_new/review
```
