# version1 + version1_zoom 실행 결과

`data/version1.mp4`와 `data/version1_zoom.mp4` 두 영상으로 활동 분석을 실행했다. 기존 전체 운동장 배경에 축구장, 8레인 트랙과 양쪽 농구장을 표시하고, 두 원본 영상과 지도를 함께 확인하는 검토 영상을 만들었다. 다른 4카메라 촬영의 사람 데이터를 합치지 않았다.

- [원본 두 영상 + 운동장 맵 검토 영상](../runs/version1_complete/review/version1_activity_review.mp4)
- [전체 공간 이용 지도](../runs/version1_complete/review/version1_activity_map.png)
- [중간 시점 미리보기](../runs/version1_complete/review/review_0306.png)
- [개인 행동·활동](../runs/version1_complete/analysis/D/people.csv), [미확정 집단 후보](../runs/version1_complete/analysis/D/candidate_groups.csv), [시간별 결과](../runs/version1_complete/analysis/D/timeline.csv)
- [축구장 밖 별도 표시 관측](../runs/version1_complete/review/outside_overlay.csv), [원천 감사](../runs/version1_complete/context/sources.json), [비교 결과](../runs/version1_complete/analysis/comparison.json)

기존 `outputs/zoom_wide_detection`의 사람 검출·좌표 보정 결과가 바로 이 두 영상에서 생성된 결과임을 확인했다. wide 928프레임, zoom 994프레임, 각각 1920×1080·30fps이며 저장된 검출도 전체 프레임까지 완료됐다. 원본 경로·해상도·프레임 수·기준 장면의 상관을 확인하고 현재 원본 SHA-256을 기록했다. 저장된 기준 영상은 색감이 달라 픽셀 단위로 동일하지 않으므로 과거 원본과의 완전한 바이트 동일성을 검증했다고 주장하지 않는다. 현재 영상의 검토 영상도 직접 디코딩해 생성했다. YOLO 사람 추론을 다시 실행하지 않고 이 검출 결과를 재사용했다.

최종 분석은 두 영상의 공통 시간 구간을 사용한다. 기준 시각 약 0.26925–30.9초, 출력은 613프레임·20fps다. Zoom의 나머지 꼬리 구간은 두 영상 공통 분석 범위에 포함되지 않는다. 기존 Zoom offset +0.26925초는 유지했고, 공통 사건으로 검증되지 않은 추정값임을 영상에 표시한다. 통합된 Global ID 역시 기존 결과를 보존한 추정 ID이며 실제 사람 수의 정답이 아니다.

축구장 measured 12,635행의 원래 좌표·ID를 보존했다. 원천 interpolated 380행과 rejected 95행은 상태 감사에 남기며 measured로 취급하지 않았다. D의 활동 판정은 보류 8,989행, 걷기 3,619행, 러닝 27행이다. 단기 Action과 장기 Activity는 별도 열이다. 단기 달리기 Action은 1,708행이지만 축구 선수의 달리기일 수 있으므로 모두 러닝 활동으로 바꾸지 않았다. 실제 활동 라벨이 없어 실제 정확도는 산출하지 않았다.

이 영상에서는 기존 집단 확인 기준을 충족한 집단이 0개다. 주요 사유는 unassociated trajectories 420프레임, separation/exchange unresolved 124프레임, warmup 59프레임, pending topology 10프레임이다. 카메라 동기화 미검증 때문에 서로 다른 카메라의 집단 관계를 확정할 수 없는 경우도 있다. 임계값을 낮춰 확정 집단을 만들지 않았다. 대신 원래 그래프가 찾은 **미확정 공간 집단 후보**를 `candidate_groups.csv`로 보존하고 검토 영상에 점선으로 표시했다. 후보 번호는 확정된 지속 집단 ID가 아니다. 점선 hull은 관측 점 사이의 관계를 설명하는 외곽선이며 내부 면적을 활동 점유로 채우지 않는다.

앞선 축구장 전용 CSV에서는 밖으로 제외됐던 검출도 복원해 별도 표시했다. 기존 raw/rejected 파일에서 축구장 밖 투영 관측 8,506행을 확인했으며, 일부는 트랙·농구장 도식 밖에 있어 표시하지 않았다. 시간 구간·관측 bin을 맞추고 같은 프레임의 기존 pitch ID 표시와 겹치는 항목을 제외한 검토 영상 표시량은 2,368행이다. 도식상 트랙 1,546행, 농구장 1 591행, 농구장 2 231행이다. 이는 프레임별 **추적 관측 행**이며 실제 사람 수나 검증된 참가·사용량이 아니다. 새 Global ID를 만들어 기존 ID에 합치지 않고 원천 `wide_*`, `zoom_*` 키를 유지했다.

축구장 밖 위치는 기존 축구장 Homography를 연장해 얻은 지면 추정이다. 트랙·농구장 높이·경계·투영 정확도가 따로 검증되지 않았기 때문에 빈 주황색 마름모로 구분하고 활동은 보류로 유지한다. 이 표시를 원래 정량 `zones.csv`의 확정 사용량에 더하지 않았다. 두 카메라의 동일 이용자가 별개 tracklet으로 남을 수 있으므로 표시 수를 실제 인원으로 합산하면 안 된다.

두 영상의 기존 스포츠공 후보 1,362행도 재사용했다. 카메라별 짧은 후보 tracklet을 만들고 같은 Homography로 입력 인터페이스에 맞췄지만 모든 행은 `ground_validated=False`다. 분석 시간 안의 1,319행과 바깥의 43행을 구분했다. 공 후보는 검토 원본 영상에 자홍색 원으로 표시하며, 검증된 소유권·접촉으로 사용한 행은 0개다. 실제 축구 참가 여부와 소유권 기반 성능은 확정하지 않았다.

원본 검출 CSV·지도 보정·원본 영상을 덮어쓰지 않았다. 새 입력 감사·공 후보 변환·밖의 관측은 `version1_complete/context/`, 5가지 설정의 분석은 `analysis/`, 검토 지도·영상은 `review/`에 있다. 재실행 시 아래의 출력 경로를 새로운 이름으로 지정한다.

```powershell
.\.venv-activity\Scripts\python.exe CV_Version1_AutoROI/activity_analysis/paired_context.py --detections outputs/zoom_wide_detection --out CV_Version1_AutoROI/runs/version1_new/context
.\.venv-activity\Scripts\python.exe CV_Version1_AutoROI/activity_analysis/run.py --source outputs/zoom_wide_detection/final --ball-csv CV_Version1_AutoROI/runs/version1_new/context/ball_metric_candidates.csv --out CV_Version1_AutoROI/runs/version1_new/analysis
.\.venv-activity\Scripts\python.exe CV_Version1_AutoROI/activity_analysis/paired_review.py --detections outputs/zoom_wide_detection --analysis CV_Version1_AutoROI/runs/version1_new/analysis --context CV_Version1_AutoROI/runs/version1_new/context --out CV_Version1_AutoROI/runs/version1_new/review
```
