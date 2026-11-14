# Computer Vision Team Project

3명이 함께 시작하는 Python 3.14 / PyTorch / torchvision / OpenCV 프로젝트입니다.
기본 환경은 CPU이며 학습 데이터와 사전학습 가중치를 자동 다운로드하지 않습니다.

## 시작하기

팀원 초대와 접속 방법은 [팀 시작 안내](docs/github-setup.md)를 참고하세요.

각자 저장소를 clone하고 [uv](https://docs.astral.sh/uv/getting-started/installation/)를 설치한 후:

```bash
uv sync --locked --group notebook
uv run python -m src.cv_project.smoke
uv run pytest -q
uv run jupyter lab
```

VS Code의 **Reopen in Container** 또는 GitHub **Code → Codespaces → Create codespace**로
동일한 개발 환경을 구성할 수도 있습니다. Codespaces 사용량과 요금은 계정 설정을 확인하세요.
개발 컨테이너는 CPU 전용입니다. GPU 서버는 별도로 연결해야 합니다.

## 프로젝트 구조

- `src/cv_project/`: 공통 전처리·모델·학습 코드
- `tests/`: 실행 및 회귀 검사
- `data/`: 로컬 데이터 (Git 제외)
- `models/`: 로컬 가중치 (Git 제외)
- `docs/experiments.md`: 실험 재현 정보
- `.github/`: CI, Issue 및 PR 템플릿

## 협업

소유자 1명과 Write 권한 팀원 2명이 각자 브랜치에서 작업하고 PR로 합칩니다.
자세한 절차는 [CONTRIBUTING.md](CONTRIBUTING.md)를 참고하세요.
CI가 main push와 PR에서 린트·포맷·이미지 전처리 및 모델 추론 검사를 실행합니다.

## GPU 사용

현재 잠금 파일은 Linux/Windows에서 CPU용 PyTorch를 사용합니다.
CUDA GPU 학습이 필요하면 GPU 서버의 드라이버와 CUDA 호환성을 먼저 확인하고,
별도 PR에서 `pyproject.toml`의 PyTorch 인덱스를 공식 CUDA 인덱스로 변경한 뒤
`uv lock`을 실행하고 `torch.cuda.is_available()`을 확인하세요.
팀 전체에 GPU 환경을 강제하기 전에 CPU CI와 의존성 구성을 함께 검토하세요.

## 사람 추적 및 공 검출 플레이어

로컬 영상의 사람 ID·이동 경로와 공을 표시하는 데스크톱 프로그램을 추가했습니다.
시작 버튼, Esc 종료, +/- 배속 조절을 지원합니다.
설치와 실행 방법은 [플레이어 안내](docs/tracking-player.md)를 참고하세요.
플레이어는 별도 가상환경을 사용하며 첫 실행 시 YOLO 가중치를 다운로드합니다.

