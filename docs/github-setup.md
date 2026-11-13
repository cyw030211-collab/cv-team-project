# GitHub 연결 마무리

현재 준비된 파일은 로컬에서 검증되었습니다. 원격 저장소 생성, 업로드, 팀원 초대,
브랜치 보호, GitHub Actions 실행은 각각 실제 완료 여부를 확인해야 합니다.

## 1. 빈 비공개 저장소 만들기

`https://github.com/new`에서 소유자를 `cyw030211-collab`, 이름을 `cv-team-project`로
설정하고 Private을 선택합니다. README, .gitignore, License는 추가하지 않습니다.
다른 이름을 사용하면 아래 URL도 해당 이름으로 바꿉니다.

## 2. 파일 업로드

압축을 풀고 프로젝트 폴더에서 실행합니다. GitHub CLI는 저장소 쓰기 및
workflow 파일 업로드 권한이 있는 본인 계정으로 로그인되어 있어야 합니다.

```bash
gh auth status
git init -b main
git add .
git commit -m "Set up collaborative computer vision environment"
git remote add origin https://github.com/cyw030211-collab/cv-team-project.git
git push -u origin main
```

## 3. 팀원 두 명 초대

저장소 Settings → Collaborators → Add people에서 정확한 GitHub 아이디를 검색해
두 명을 초대합니다. 개인 저장소의 협업자는 코드 수정 권한을 갖습니다.
초대받은 두 사람이 수락해야 공동 작업이 가능합니다. 계정 비밀번호는 공유하지 않습니다.

## 4. main 보호 및 CI 확인

Settings → Rules → Rulesets 또는 Branches에서 `main`을 대상으로 PR 필수,
최소 승인 1명, 상태 검사 `checks` 필수, force push 및 삭제 차단을 설정합니다.
상태 검사는 첫 Actions 실행 후 선택할 수 있습니다.
비공개 개인 저장소의 강제 보호 기능은 GitHub 요금제에 따라 제한될 수 있습니다.
설정이 적용되기 전에는 CONTRIBUTING.md의 PR 절차를 팀 규칙으로 따릅니다.

Actions 탭에서 CI 성공을 확인하고 테스트 PR로 리뷰 및 병합 흐름을 확인합니다.
개발 컨테이너 설정 파일은 준비되어 있으나 실제 Codespace 생성은 별도 확인이 필요합니다.
