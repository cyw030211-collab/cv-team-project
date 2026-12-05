# 실제 소스·의존성·라이선스 검토

2026-12-06 공개 저장소의 기본 브랜치 SHA를 API로 확인하고 아래 파일만 고정 커밋으로 내려받아 읽었다. 전체 저장소를 이 프로젝트로 복사하지 않았다. 원본 목록·파일 SHA-256은 `source_manifest.json`, 실제 검토 사본은 실행 PC의 `outputs/global_id_research/`에 있다.

| 저장소 / 고정 커밋 | 확인한 구현 | 의존성·라이선스와 채택 판단 |
|---|---|---|
| [multicam-3d-tracking](https://github.com/alexandergg/multicam-3d-tracking/blob/71bb059bebb0e82a4c89b1a586f6bdbac71e6941/src/multicam_tracker/fusion.py) `71bb059` | fusion.py, config.py, bytetrack.py의 지속 affinity, clustering, Hungarian, 등속 칼만·birth/aging | MIT. Python≥3.11, ultralytics/rerun/huggingface-hub 등. identity lifecycle 개념을 참고했고 같은 카메라의 동시 관측 충돌과 모호성 검사·반복 증거를 별도 구현했다. 단순 평균 위치·고정 거리 cluster는 가져오지 않았다. |
| [UCMCTrack](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/detector/mapper.py) `7851a49` | mapper.py의 영상→지면 Jacobian 공분산, kalman.py의 innovation covariance와 distance+logdet, ucmc.py의 assignment/lifecycle | MIT. filterpy, lap 등 확인. 현재 Homography와 맞는 `JΣJᵀ` 및 칼만 원리를 NumPy/SciPy로 독립 구현했다. UCMC의 camera intrinsics/extrinsics 포맷이나 고유 임계값을 그대로 이식하지 않았다. 본 구현 비용은 gate-normalized Mahalanobis이며 UCMC의 MMD 전체와 동일하지 않다. |
| [deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid/blob/f8cd150fdf77e8d9e1ed143b7f308c2c609ded50/torchreid/models/osnet.py) `f8cd150` | OSBlock/ChannelGate/OSNet forward, feature_extractor.py의 256×128 RGB/ImageNet 정규화, 공식 MODEL_ZOO | 코드 MIT. 전체 패키지는 Cython/h5py/tb-nightly/yacs/gdown 등 넓은 의존성을 가져온다. OSNet 아키텍처 한 파일만 `_vendor`에 MIT 원문과 함께 포함하고 torch+OpenCV로 추출했다. 공식 Market1501 x0.25 가중치를 엄격하게 load하고 해시를 저장했다. 가중치는 버전 관리·재배포하지 않았다. 코드 라이선스와 데이터/가중치 이용 조건은 구분한다. |
| [mctracker](https://github.com/apennisi/mctracker/blob/29a89046f796f84eac922b2dc9cf4cd6c7aebb6b/src/tracker/src/tracker.cpp) `29a8904` | tracker.cpp의 카메라별 proximity association, hypothesis.cpp의 dummy/Hungarian 비용, kalman.cpp 및 CMakeLists | MIT. C++11/14, OpenCV, yaml-cpp와 기존 detector 모듈. 고정 30px 근접 규칙과 C++ 시스템 전체를 현재 미터 CSV 파이프라인으로 옮길 실익이 낮아 구현은 사용하지 않았다. |
| [TrackTacular](https://github.com/tteepe/TrackTacular/blob/d9a0a3b88640f1cf4ad81810f6082f44cbd65efc/WorldTrack/tracking/multitracker.py) `d9a0a3b` | multitracker.py의 New/Tracked/Lost 상태·재활성화와 kalman_filter.py, requirements.txt | 확인한 트리에 최상위 라이선스 파일이 없고 GitHub license metadata도 null이었다. Lightning/mmcv/nuScenes 등 학습형 BEV 의존성이 크다. 현재 지면 CSV 후처리와 비용 대비 맞지 않아 코드·모델을 복사하지 않았다. |

OSNet 선택 파일을 제외한 새 추적 코드는 기존 프로젝트 데이터 형식에 맞춰 독립 작성했다. 참고 프로젝트의 주장이나 벤치마크를 우리 영상의 성능으로 인용하지 않았다. 사전학습 모델의 성능 표 역시 우리 야간 운동장·같은 팀 유니폼의 재식별 정확도를 보장하지 않는다.
