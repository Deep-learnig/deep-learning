# Reachy Mini 약국 수어 통역 (임시 저장소)

비장애인 약사와 수어를 쓰는 손님 사이를 Reachy Mini가 이어줍니다.

## 실행 (더미 데이터, 로봇 불필요, Python 3.10+)
    python main.py
    python -m unittest discover -s tests -t .

로봇/시뮬레이터: `pip install reachy-mini` 후 데몬을 켜고 `python main.py --robot`
(이때도 인식·음성은 더미, 몸짓만 실제)

## 흐름
약사 "어서오세요" → 로봇 인사 → 수어 인식 → 문장 변환 → 화면 확인(네/아니요)
→ 약사에게 음성 출력 → 약사 말 자막 + 의도별 몸짓 → 반복 → "안녕히 가세요" → 끝 인사

## 담당
| 폴더 | 내용 | 담당 |
|---|---|---|
| app/sign | 웹캠 수어 인식 | 임수종 |
| app/speech, app/language | STT, TTS, 문장 변환, 의도 분류 | 음성·언어 담당 |
| app/pipeline.py, app/robot, main.py | 전체 연결, 로봇 몸짓, 시연 | 연결 담당 |
| app/ui | 자막·확인 화면 | 미정 |
| docs | 발표 자료 | 미정 (AI 활용) |

## 완료 기준
- [ ] 약국 어휘 (개수 미정) 인식 정확도 80% 이상
- [ ] 단어 2~4개 → 자연스러운 문장
- [ ] 네/아니요 확인 후에만 음성 출력
- [ ] 약사 말 종료 후 3초 안에 자막
- [ ] 질문/안내/사과 몸짓
- [ ] 로봇 안내 멘트(시작, 재요청, 끝) + 자막

협업 규칙은 [CONTRIBUTING.md](CONTRIBUTING.md)
