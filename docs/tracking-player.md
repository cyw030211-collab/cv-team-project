# 사람 추적 및 공 검출 플레이어

`텀프.py`는 로컬 영상에서 사람의 ID와 이동 경로, 공 검출 결과를 표시하는 데스크톱 프로그램입니다.

## 설치와 실행

Python 3.14와 Tkinter가 있는 로컬 데스크톱 환경에서 실행하세요. 기본 Codespaces/CI에는 영상 표시용 데스크톱이 없습니다.
기존 uv 프로젝트 환경과 분리하여 설치합니다. 아래는 Windows PowerShell 기준입니다.

```powershell
python -m venv .venv-tracking
.\.venv-tracking\Scripts\python.exe -m pip install -r requirements-tracking.txt
.\.venv-tracking\Scripts\python.exe 텀프.py --source "C:\videos\test3.mp4"
```

Linux/macOS에서는 가상환경의 `bin/python`을 사용하고, OS에 맞게 Tkinter와 그래픽 화면을 준비하세요.
`--source`를 생략하면 스크립트와 같은 폴더의 `test3.mp4`를 사용합니다.
영상은 Git에 포함하지 않으므로 직접 준비하거나 창의 **영상 선택** 버튼으로 선택하세요.

처음 **시작**을 누르면 인터넷에서 사전 학습된 `yolo11n.pt`를 다운로드합니다.
이후에는 스크립트와 같은 폴더의 가중치를 사용합니다. 가중치 파일은 Git에 포함하지 않습니다.

## 조작과 표시

- **시작**: 선택한 영상 재생 및 분석. 다시 시작하면 사람 ID와 이동 경로 초기화.
- **영상 선택**: 분석할 로컬 영상 변경.
- **+ / -** 키 또는 버튼: 0.25, 0.5, 1, 1.5, 2, 3, 4배속 조절.
- **Esc** 또는 창 닫기: 재생 종료 및 저장 파일 마무리.
- 사람: ID별 색상 박스와 최근 약 3초의 이동 경로.
- 공: 노란 박스·원과 검출 신뢰도. 공은 검출만 하며 사람의 추적 ID와 분리.

## 옵션

```powershell
.\.venv-tracking\Scripts\python.exe 텀프.py --source "C:\videos\test1.mp4" --imgsz 1280 --conf 0.1 --ball-conf 0.25 --output outputs\test1_tracking.mp4
```

추론 입력 크기는 기본 1920입니다. 작은 사람과 공의 특징을 유지하지만 연산량이 큽니다.
`--imgsz`를 낮추면 처리 속도가 빨라질 수 있고 작은 물체를 놓칠 수 있습니다.
배속에 비해 연산이 느리면 중간 프레임의 분석을 생략하여 재생 진행 속도를 맞춥니다.
따라서 빠른 이동, 가림, 고배속에서는 사람 ID가 바뀌거나 공을 놓칠 수 있습니다.

기본 결과 파일은 입력 영상 옆의 `입력이름_tracking.mp4`이며 기존 같은 이름의 파일을 덮어씁니다.
저장 영상에는 오디오가 없습니다. 재생 배속과 무관하게 원래 FPS와 길이를 유지하며,
분석을 생략한 구간에는 직전 표시 프레임을 반복합니다. 조기 종료하면 그 시점까지 저장합니다.

## 의존성

`requirements-tracking.txt`는 검증한 Ultralytics 버전을 지정합니다.
플레이어 전용 가상환경을 사용하므로 기존 `pyproject.toml`과 `uv.lock`의 기본 환경은 바꾸지 않습니다.
학습 데이터나 영상, 생성 결과, 모델 가중치를 커밋하지 마세요.

