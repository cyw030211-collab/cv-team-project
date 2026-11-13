# 팀원 초대와 시작하기

## 팀원 두 명 초대

[Settings → Collaborators](https://github.com/cyw030211-collab/cv-team-project/settings/access)에서
Add people을 누르고 두 팀원의 GitHub 아이디를 검색해 초대하세요.
개인 저장소의 협업자는 코드 수정 권한을 갖습니다. 초대받은 사람이 수락해야
비공개 저장소에 접근할 수 있습니다. 각자 자신의 계정을 사용하세요.

## 각자 개발 환경 시작

VS Code와 Docker를 사용하는 경우 저장소를 clone한 뒤 Reopen in Container를 선택하세요.
Docker 없이 진행하려면 Python 3.14와 uv를 설치하고 아래 명령을 실행하세요.

```bash
git clone https://github.com/cyw030211-collab/cv-team-project.git
cd cv-team-project
uv sync --locked --group notebook
uv run python -m src.cv_project.smoke
uv run pytest -q
uv run jupyter lab
```

Windows에서는 GitHub Desktop으로 clone하거나 Git을 설치해서 위 명령을 실행할 수 있습니다.
비공개 저장소 clone 시 각자의 GitHub 계정으로 인증하세요.
Codespaces를 사용하면 Code → Codespaces에서 개인 환경을 생성할 수 있습니다.
사용량과 요금은 본인 계정 설정을 확인하세요. 개발 컨테이너 및 Codespaces의 실제
생성은 아직 검증하지 않았으며, Python 설치와 모델 추론은 로컬 및 CI에서 검증합니다.
기본 개발 환경은 CPU용이며 GPU 서버는 포함되지 않습니다.

## PR로 공동 작업

Issue마다 담당자와 완료 기준을 정하고, 각자 브랜치에서 작업한 뒤 PR을 만드세요.
다른 팀원 1명의 리뷰와 CI 성공을 확인한 후 병합하세요.
데이터, 가중치, 비밀키는 Git에 올리지 않습니다. CONTRIBUTING.md를 참고하세요.

## main 보호 설정

현재 앱 권한으로 브랜치 보호 API에 접근할 수 없어 강제 보호 설정은 완료되지 않았습니다.
저장소 Settings → Rules → Rulesets 또는 Branches에서 main을 대상으로
PR 필수, 최소 승인 1명, 상태 검사 checks 필수, force push 및 삭제 차단을 설정하세요.
비공개 개인 저장소의 강제 보호 기능은 GitHub 요금제에 따라 제한될 수 있습니다.
해당 기능을 사용할 수 없다면 CONTRIBUTING.md의 PR 절차를 팀 규칙으로 따르세요.
