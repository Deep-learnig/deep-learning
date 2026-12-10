# 언어 처리 모듈 (Language)

## 1. 개요

한국수어 인식 결과를 자연스러운 한국어 문장으로 변환하고, 약사의 발화 의도를 분류하는 모듈이다.

Google Gemini API를 이용한 LLM 기반 처리를 수행하며,
API 호출 실패 시에도 대화가 진행될 수 있도록 문장 매칭 및 조건문 기반 대체 기능을 구현하였다.

기존 app/interfaces.py의 Language 인터페이스에 맞추어 GeminiLanguage 클래스를 구현하였다.

## 2. 사용 기술

| 항목 | 내용 |
|---|---|
| LLM | Gemini 3.5 Flash-Lite |
| 모델명 | gemini-3.5-flash-lite |
| google-genai | 3.9.0 |
| python-dotenv | 1.2.4 |

위 라이브러리 버전은 개별 테스트 환경 기준이다.

## 3. 파일 구조

- gemini.py: 문장 변환 및 의도 분류 구현
- dummy.py: 기존 테스트용 언어 처리 모듈
- requirements.txt: 필요 라이브러리 목록
- README.md: 모듈 설명 및 사용 방법

## 4. 설치 및 환경 설정

프로젝트 루트에서 가상환경 활성화 후 실행한다.

```bash
uv pip install -r app/language/requirements.txt
```

Google AI Studio에서 Gemini API 키를 발급받는다.

https://aistudio.google.com/apikey

프로젝트 루트의 .env 파일에 다음 내용을 작성한다.

```env
GEMINI_API_KEY=발급받은_API_키
GEMINI_MODEL=gemini-3.5-flash-lite
```

API 키가 포함된 .env 파일은 GitHub에 업로드하지 않는다.

## 5. 수어 문장 변환

### 처리 과정

1. 수어 인식 모듈의 단어 리스트 입력
2. 단어 리스트를 JSON 문자열로 변환
3. 문장 변환 프롬프트와 함께 Gemini API 호출
4. 자연스러운 한국어 문장 반환
5. API 실패 시 대체 문장 변환 실행

### 프롬프트 설계

수어 모듈의 translate.py에 작성된 프롬프트를
참고하여 기존 Language 인터페이스에 맞게 구현하였다.

- 자연스러운 한국어 존댓말로 변환
- 입력에 없는 증상, 시간, 부위, 정도, 요청 추가 금지
- 필요한 조사 및 어미 추가
- 설명 없이 문장만 출력
- 대화 상황 임의 추측 방지

### 변환 예시

| 입력 | 출력 |
|---|---|
| ["배", "아프다"] | 배가 아파요. |
| ["머리", "아프다", "어제"] | 어제부터 머리가 아파요. |
| ["콧물"] | 콧물이 나요. |

### 대체 문장 변환

API 키가 없거나 API 호출에 실패한 경우 다음 순서로
문장 변환을 수행한다.

1. 단독 시간 표현 처리
2. 기존 data/sentences.json의 문장 예시 검색
3. 추가 문장 변환 예시 검색
4. 일치하는 문장이 없으면 단어를 이어 붙여 반환

빈 단어 리스트는 빈 문자열을 반환한다.

## 6. 약사 발화 의도 분류

약사의 STT 인식 결과를 다음 세 가지 의도로 분류한다.

| 의도 | 반환값 | 연결되는 로봇 동작 |
|---|---|---|
| 질문 | Intent.QUESTION | 고개 갸우뚱 |
| 안내 | Intent.INFO | 고개 끄덕임 |
| 사과 | Intent.APOLOGY | 고개 숙임 |

문장 변환과 동일한 Gemini API 호출 함수를 사용하며,
의도 분류 전용 프롬프트를 전달한다.

LLM의 응답을 기존 Intent 열거형으로 변환하여 반환한다.

### 대체 의도 분류

API 호출 실패 또는 정의되지 않은 응답이 반환되면
다음과 같은 조건문 기반 분류를 수행한다.

1. 사과 관련 표현 확인
2. 물음표 확인
3. 질문형 어미 및 의문사 확인
4. 나머지는 안내로 분류

## 7. Gemini API 설정

- 모델: gemini-3.5-flash-lite
- temperature: 0.0
- max_output_tokens: 200
- thinking_level: minimal
- timeout: 10000ms
- attempts: 1

응답의 일관성과 처리 속도를 고려하여 설정하였다.

API 호출 시 응답 시간을 측정하여 터미널에 출력한다.

## 8. 인터페이스 및 사용 방법

```python
from app.language.gemini import GeminiLanguage

language = GeminiLanguage()
```

### 문장 변환

```python
sentence = language.to_sentence(["배", "아프다"])
print(sentence)
```

- 입력: 수어 단어 리스트(list[str])
- 반환: 자연스러운 문장(str)

### 의도 분류

```python
intent = language.classify_intent("언제부터 아프셨나요?")
print(intent.value)
```

- 입력: 약사의 발화 문자열(str)
- 반환: Intent

## 9. 개별 실행 테스트

프로젝트 루트에서 실행한다.

```bash
python -m app.language.gemini
```

문장 변환 3개, 의도 분류 3개에 대한 실제 Gemini API 호출 테스트를 수행한다.

## 10. 테스트 결과

테스트 환경: macOS(MacBook Air), Python 3.12

### 문장 변환

| 입력 | 출력 | 응답 시간 |
|---|---|---:|
| 배, 아프다 | 배가 아파요. | 3.61초 |
| 머리, 아프다, 어제 | 어제부터 머리가 아파요. | 0.81초 |
| 콧물 | 콧물이 나요. | 0.71초 |

### 의도 분류

| 입력 | 결과 | 응답 시간 |
|---|---|---:|
| 언제부터 아프셨나요? | question | 0.72초 |
| 잠시만 기다려 주세요. | info | 4.71초 |
| 죄송합니다. | apology | 0.72초 |

### 결과 요약

- 문장 변환 테스트: 3/3 성공
- 의도 분류 테스트: 3/3 성공
- 전체 평균 응답 시간: 1.88초
- 최소 응답 시간: 0.71초
- 최대 응답 시간: 4.71초
- API 키 미설정 및 API 오류 시 대체 기능 동작 확인

응답 시간은 네트워크 및 서버 상태에 따라 달라질 수 있다.
위 결과는 6건의 개별 테스트 기준이다.

## 11. 통합 시 참고 사항

- main.py에서 GeminiLanguage 객체를 생성하여 연결
- 기존 Language 및 Intent 인터페이스 변경 없음
- 수어 모듈을 직접 import하지 않음
- .env 파일 및 인터넷 연결 필요
- 무료 API 호출 제한에 유의
  (개별 테스트 계정 기준 분당 15회)
- API 실패 시 기존 문장 예시 및 조건문 기반 처리
- 실제 환자 개인정보 대신 가상의 시연 데이터 사용
- 시연 환경에서 API 응답 지연이 발생하는 경우
  기존 문장 매칭 기능 우선 사용을 고려할 수 있음

  ## 12. 개발 환경 및 운영체제 호환성

- 개발 및 개별 테스트 환경: macOS (MacBook Air), Python 3.12
- 운영체제에 종속적인 파일 경로를 사용하지 않음
- Windows 환경에서의 실제 동작은 아직 검증하지 않음
- 최종 시연 환경에서 Gemini API 연동 및 응답 속도 확인 필요