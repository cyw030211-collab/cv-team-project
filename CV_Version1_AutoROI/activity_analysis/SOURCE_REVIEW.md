# 외부 소스 검토 및 적용 범위

2026-12-05에 실제 소스, 형식, 의존성, 라이선스와 제공된 테스트를 확인했다. 세 프로젝트를 통째로 설치하거나 복사하지 않았다. 새 분석 코드는 수식과 알고리즘을 참고해 독립 구현했고, MIT 고지 원문은 `licenses/`에 보관했다. 프로젝트별 고정 커밋과 팀 모듈의 파일별 Git blob SHA는 `source_manifest.json`에 있다.

| 프로젝트 | 고정 커밋 | 검토한 실제 파일 |
|---|---|---|
| PedPy | `0604d9af80eeced0fe16d65d503ea78381dae11a` | `pedpy/methods/speed_calculator.py`, `acceleration_calculator.py`, `pedpy/data/trajectory_data.py`, `tests/unit_tests/methods/test_speed_calculator.py`, `pyproject.toml`, `LICENSE` |
| Moneyball | `cd6cc307f4d8d89cec8893dc33aa84edec79f838` | `soccer_cv/metrics/possession.py`, `ball_fallback.py`, `soccer_cv/types.py`, `requirements.txt`, `pyproject.toml`, `LICENSE` |
| Scalable Crowd Analysis | `ad884409c783d0c952bb446763daf999f249da8d` | `src/detection.py`, `proximity.py`, `scenario.py`, `requirements.txt`, `LICENSE.txt` |

PedPy는 보행자별 `id`, `frame`, `x`, `y`와 frame rate를 사용하는 미터 좌표 궤적 모델이다. 속도는 전후 `frame_step`의 변위/시간이며, 경계에서 제외·대칭 축소·단측 계산을 선택한다. 가속도 역시 시간 간격을 명시한 변위 차분으로 구한다. 테스트는 속도와 공간 셀의 행 수 불일치, 측정선, 방향별 속도 등을 검증한다. 활동 분류 기능은 없다. 검토 버전은 Python >=3.11과 NumPy 2, pandas 3, Shapely 2, SciPy, matplotlib, h5py를 요구한다.

이 프로젝트에는 이미 Kalman 계열 필터의 `vx_mps`, `vy_mps`, `speed_mps`가 있다. `movement.py`는 이를 덮어쓰지 않고 단측 시간 차분과 실제 초 단위 최소제곱 속도를 별도 계산한다. 온라인 판정에서 미래 위치를 사용하지 않기 위해 PedPy의 기본 대칭 창을 그대로 사용하지 않았다. 따라서 출력 `interval_speed_mps`는 **PedPy 수식을 적용한 단측 비교값**이며 설치된 PedPy를 직접 실행한 결과가 아니다. 정답 운동학과 잡음을 가진 합성 궤적으로 단위·오차를 검증하고 실제 CSV에서는 기존 속도와 차이 및 흔들림을 비교했다. 더 부드러운 값이 더 정확하다고 결론짓지는 않는다. Voronoi 밀도는 관측 경계와 보행 가능 영역의 검증이 부족하고 의존성이 늘어나므로 적용하지 않았다. 대신 관측 셀의 ID·초와 밀도를 제공한다.

참조: [속도 소스](https://github.com/PedestrianDynamics/PedPy/blob/0604d9af80eeced0fe16d65d503ea78381dae11a/pedpy/methods/speed_calculator.py), [테스트](https://github.com/PedestrianDynamics/PedPy/blob/0604d9af80eeced0fe16d65d503ea78381dae11a/tests/unit_tests/methods/test_speed_calculator.py).

Moneyball은 영상 픽셀의 공 중심과 사람 발 위치를 비교한다. 가장 가까운 후보를 3프레임 확인하고, 공 누락 시 이전 소유자를 1.2초 유지하는 상태기계다. 기본 거리 95px, 분석 FPS 8에 의존한다. 공이 멀거나 사람이 없을 때 후보 상태를 초기화하지 않는 경로가 있고, 누락 중의 출력 유지와 실제 접촉 관측을 별도 증거로 구분하지 않는다. `ball_fallback.py`는 움직임 마스크와 원형성·면적·이전 위치를 사용한 공 후보 검출이다. 나뭇가지, 그림자와 원근 변화 때문에 실제 데이터에 그대로 적용하지 않았다. 의존성에는 NumPy <2, OpenCV, pydantic, scikit-learn, supervision, ultralytics 등이 있다. 조사한 Git tree에는 테스트 파일/디렉터리가 없었으므로 upstream 테스트를 실행했다고 주장하지 않는다.

`ball.py`는 거리 단위를 미터, 확인 기간을 실제 초로 바꿨다. 애매한 최근접 거리, 지면 투영 미검증, 낮은 검출 신뢰도, 카메라 동기화 미검증을 별도로 처리한다. 누락 유지 상태에서는 접촉이나 소유권 변경 증거를 만들지 않는다. 공 ID별로 두 번 이상의 변경과 두 명 이상의 후보가 있어야 집단의 축구 증거를 인정한다. 사람 한 명의 일회 접촉은 충분하지 않으며, 공 접촉이 없는 기존 집단 구성원도 제외하지 않는다. 공 후보 자체의 ID와 사람 Global ID는 독립적이다. 후보 ID는 실제 공의 영구 ID라는 뜻이 아니다.

참조: [소유권 소스](https://github.com/SMozaffar/moneyball/blob/cd6cc307f4d8d89cec8893dc33aa84edec79f838/soccer_cv/metrics/possession.py), [보완 검출](https://github.com/SMozaffar/moneyball/blob/cd6cc307f4d8d89cec8893dc33aa84edec79f838/soccer_cv/metrics/ball_fallback.py).

Scalable Crowd Analysis는 등간격 궤적에서 `[x,y,vx,vy]`를 최소제곱으로 추출한다. Quick Shift는 위치·속도의 블록 최대 거리를 사용하며 밀도가 더 높은 이웃으로 연결한다. 원본은 속도 합을 밀도로 사용하므로 정지 궤적의 밀도가 0이고, 동일 밀도 처리와 중심 라벨 순서에 무작위성이 있다. KD-tree의 유클리드 후보 반경과 후속 블록 최대 거리의 차이도 경계 이웃에 영향을 준다. Temporal Cohesion은 같은 궤적의 후속 tracklet을 geometric sampling으로 연결하고, Hierarchical Merging은 군집 부피와 교차 cohesion의 점수를 heap으로 합친다. `proximity.py`는 1·2 hop 그래프와 stochastic proximity embedding이며, 검출기 자체가 아니다. 위치를 재배치하는 embedding은 이미 미터 좌표로 보정된 원천 데이터에는 적용하지 않았다. Python 2.7 환경의 NumPy/SciPy/matplotlib 의존성을 그대로 이식하지 않았다. 정식 테스트 스위트는 없고 `scenario.py`·`simulate.py` 중심 예제가 제공된다. `scenario.py`의 경로/모의 궤적 생성 코드를 확인했다.

`patterns.py`는 위치/속도를 각각 5m/1.5m·s⁻¹로 정규화한 블록 최대 거리와 결정적 Quick Shift를 구현한다. Gaussian 이웃 밀도는 정지 패턴도 표현한다. 개인의 속도 지속성을 같은 연속 추적 구간에서 유지하므로 잠깐 다른 모드에 합류해 패턴 ID가 바뀌어도 러너의 지속성 증거가 사라지지 않는다. 원본의 무작위 미래 tracklet sampling과 전역 계층 병합은 사용하지 않았다. 이들을 사회적 집단 증거로 사용하면 독립 러너를 합칠 위험이 있어, 사회적 집단의 분리·병합은 기존 공간 관계·교류 검증과 생애주기에 맡겼다. 새 모듈은 Python 3.11 문법이며 실제 실행/테스트 환경은 Python 3.12.10이다.

참조: [tracklet·Quick Shift·cohesion·계층 병합](https://github.com/stijnh/scalable-crowd-analysis/blob/ad884409c783d0c952bb446763daf999f249da8d/src/detection.py), [근접 그래프·embedding](https://github.com/stijnh/scalable-crowd-analysis/blob/ad884409c783d0c952bb446763daf999f249da8d/src/proximity.py).

팀의 기존 코드는 `baseline_snapshot/`에 비교용으로만 보존했다. 저장된 모든 파일의 Git blob SHA가 원격 조회 값과 일치함을 검증했다. 이 스냅샷은 팀 코드이며 외부 MIT 프로젝트의 라이선스를 임의로 부여하지 않았다. 원래 모듈의 독립 실행 경로가 달라지므로 스냅샷 `run.py`를 직접 실행하지 말고 상위 `run.py`의 adapter를 사용한다.
