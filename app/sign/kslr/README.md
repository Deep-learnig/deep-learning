# sign: 약국 수어 인식 모듈

웹캠 수어 -> MediaPipe 키포인트 -> GRU 단어 분류(state별 허용 어휘) -> LLM 존댓말 문장.

## 환경
`.venv-sign` (C:\Python314 기반). 기존 `.venv` 는 앱 터미널에서 기본 Python 경로를 못 찾아서 따로 만듦.
```powershell
uv venv --python C:\Python314\python.exe .venv-sign
uv pip install --python .venv-sign\Scripts\python.exe -r sign/requirements.txt
```
키: 프로젝트 루트 `.env` 에 `ANTHROPIC_API_KEY=...` (LLM), AI Hub 키는 `$env:AIHUB_APIKEY` (git에 안 올라감).
아래 명령은 모두 `C:\Users\user\reachy-mini` 에서, `py` = `.venv-sign\Scripts\python.exe`.

## Phase 0~1 데이터 / 어휘 (`data_prep/`)
| 명령 | 결과 |
|---|---|
| `py sign/data_prep/vocab_match.py` | 단어 라벨에서 14개 어휘 검색 -> `word_index.json` |
| `py sign/data_prep/sen_match.py` | 문장 라벨에서 단어 구간 검색 -> `sen_index.json` |
| `py sign/data_prep/build_targets.py` | 추출할 정면 영상 구간 목록 -> `targets.json` |

AI Hub에 있는 단어: 머리, 목, 아프다, 콧물(단어 영상), 배, 오늘, 감사합니다(문장 영상에서 잘라냄),
네<-맞다, 아니요<-아니다(대체, 팀 확인 필요). **직접 촬영 필요: 허리, 어제, 일주일, 열, 기침.**

## Phase 2 키포인트 추출
- `features.py`: 양손 21x2 + 상체 7점, x,y. 어깨 중심 원점·어깨 너비 1, 손 없는 프레임 0, 손 보이는 프레임 50% 미만 영상 제외, 30프레임.
  **학습과 실시간이 이 파일을 같이 씀.** MediaPipe 1.3.0 (예전 `mp.solutions.holistic` 없음 -> `HolisticLandmarker`).
- AI Hub: `py sign/data_prep/stream_extract.py --auto` (국내 IP 필요. zip을 저장하지 않고 스트리밍. 다시 실행하면 이어서)
- 직접 촬영: `data/custom/단어_촬영자_번호.mp4` 넣고 `py sign/data_prep/extract_custom.py`
- 확인: `data/npy/{단어}/` 파일 수, `data/npy/done.json` (zip별 처리 기록)

## Phase 3 학습 (`train/`)
`py sign/train/train.py` -> `train/model.pt`, `train/report.txt` (단어별 정확도 + confusion matrix). 목표 val 0.80.
촬영자 기준 train/val 분리, 증강: 회전 ±10°, 스케일, 시간 늘이기, 좌우 반전(`config.MIRROR_SAFE` 단어만, 지금은 비어 있음).
점검: `py sign/train/train.py --synthetic`

## Phase 4 실시간 (`realtime/`)
`py sign/realtime/live.py --state SYMPTOM` 디버그 화면 (q 종료). 단어 끝: 손 내림 또는 0.5초 멈춤, 문장 끝: 손 2초 내림.
state 허용 어휘로 softmax 다시 계산, 0.6 미만이면 버리고 "다시 해주세요". 임계값은 `config.py`.
점검: `py sign/realtime/live.py --selftest`

## Phase 5 문장 (`translate/`)
`py sign/translate/translate.py WHEN 어제` -> "어제부터 아팠어요". 제공자 `config.LLM_PROVIDER` (anthropic | openai | none), 실패하면 단어 이어 붙임.
점검: `py sign/translate/translate.py --selftest`

## Phase 6 연결 (`api.py`)
```python
from api import recognize          # sign/ 를 sys.path에
recognize("SYMPTOM")  # {"state": "SYMPTOM", "gloss": ["머리", "아프다"], "sentence": "머리가 아파요", "confidence": 0.87}
```
`$env:SIGN_MOCK="1"` 이면 웹캠 없이 `mock/{state}.json` 반환. `$env:SIGN_DEBUG="1"` 이면 디버그 화면.
팀 저장소(`app/interfaces.py`)의 `SignRecognizer.recognize_words()/recognize_yes_no()` 와는 형식이 다름 -> 연결 담당과 맞출 것.

## 현재 상태 (2026-12-10 14:36, 자동 갱신)
- 단어별 클립 수 (촬영자 수):
  머리 15 (14명), 배 12 (6명), 목 15 (14명), 아프다 27 (14명), 오늘 6 (6명), 콧물 15 (14명), 네 37 (7명), 아니요 12 (6명), 감사합니다 6 (6명)
- 데이터 없음 (인식 불가): 허리, 어제, 일주일, 열, 기침
- 모델 `train/model.pt` val 정확도 1.000 (보고서 `train/report.txt`, 모델 파일은 git에 없음 -> `train/train.py` 로 학습)
- 데이터 출처: AI Hub 영상에서 MediaPipe로 뽑은 것(`*_REALnn_*.npy`) + AI Hub 키포인트 zip(OpenPose)을 같은 형식으로 바꾼 것(`kp_*.npy`, `data_prep/kp_extract.py`)
  - 키포인트 zip이 영상 zip보다 5배 작아서 단어 데이터는 이쪽으로 받음. 같은 단어로 비교해 좌표/좌우 일치 확인함
- 처리한 키포인트 zip: 39600, 39602, 39603, 39604, 39605, 39606, 39607, 39608, 39609, 39610, 39611, 39612, 39614, 39616
- val은 한 사람(촬영자 단위 분리)이라 수치는 참고용. 웹캠 실시간은 아직 실제로 해보지 않음
