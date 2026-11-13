# 3인 협업 규칙

1. Issue에 목표·완료 기준을 적고 담당자 1명을 지정합니다.
2. `git switch -c feat/<issue-number>-<description>`로 작업 브랜치를 만듭니다.
3. 변경을 커밋하고 브랜치를 push한 뒤 main으로 Pull Request를 엽니다.
4. 다른 팀원 1명에게 리뷰를 요청하고 CI가 통과하면 squash merge합니다.
5. 각자 로컬 환경 또는 개인 Codespace를 사용합니다. 같은 작업 폴더를 공유하지 않습니다.

역할은 데이터·모델·평가/통합으로 나누되 매주 교대할 수 있습니다.
main 직접 push 금지는 저장소 규칙 설정이 완료되어야 강제됩니다.

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

데이터, 가중치, 토큰, `.env`는 커밋하지 마세요. 노트북은 출력과 민감정보를 지운 뒤
올리고 재사용 코드는 `src/cv_project/`로 이동하세요. 프로젝트 라이선스는 팀 합의 후 정합니다.
