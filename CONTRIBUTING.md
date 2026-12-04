# 협업 규칙

## 모듈
1. 모듈끼리 직접 import 하지 않는다. 연결은 pipeline.py / main.py 에서만.
2. 주고받는 형식은 app/interfaces.py 가 기준. 수정은 PR + 관련 담당자 확인.
3. 실제 구현은 새 파일(예: app/sign/webcam.py)로 만들고, dummy.py 는 테스트용으로 남긴다.
4. 손님이 "네"로 확정하기 전의 문장은 음성으로 내보내지 않는다.

## Git
- main 에 직접 push 하지 않는다.
- 브랜치: feat/sign-…, feat/speech-…, feat/robot-…
- PR 전에 `python main.py` 와 테스트 통과, 1명 이상 확인 후 merge.
- API 키(.env), 손님/팀원 얼굴 영상, 큰 모델 파일은 올리지 않는다.
