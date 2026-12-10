import os
import json
import time
from pathlib import Path

from google import genai
from google.genai import types
from dotenv import load_dotenv

from app.interfaces import Intent


# 프로젝트 최상위 폴더
ROOT = Path(__file__).resolve().parents[2]

# .env 파일 불러오기
load_dotenv(ROOT / ".env")


# 수종 님의 translate.py 프롬프트 참고
SYSTEM_PROMPT = """
너는 약국에서 청각장애인 손님의 한국수어 단어(글로스)를 약사에게 전할 한국어 문장으로 바꾼다.

규칙:
1. 손님이 약사에게 하는 말로, 자연스러운 존댓말(해요체) 한 문장만 출력한다.
2. 글로스에 없는 내용(증상, 시간, 부위, 정도, 요청)은 절대 추가하지 않는다.
3. 필요한 조사와 어미를 붙여 문장을 완성한다.
4. 설명, 따옴표, 줄바꿈 없이 문장만 출력한다.
5. 대화 상황을 알 수 없는 경우, 입력에 없는 상황을 임의로 추측하지 않는다.

예시:
["배", "아프다"] -> 배가 아파요.
["머리", "아프다", "어제"] -> 어제부터 머리가 아파요.
["목", "아프다"] -> 목이 아파요.
["콧물"] -> 콧물이 나요.
["열"] -> 열이 나요.
["네", "열"] -> 네, 열도 있어요.
["오늘"] -> 오늘이요.
["어제"] -> 어제요.
["감사합니다"] -> 감사합니다.
"""

# 약사 발화 의도 분류 프롬프트
INTENT_PROMPT = """
너는 약국에서 약사의 발화 의도를 분류하는 시스템이다.

다음 세 가지 중 하나로 분류한다.

1. question: 손님에게 정보를 묻거나 확인하는 발화
2. info: 가격, 복약 방법, 안내, 인사, 요청 등의 발화
3. apology: 사과하거나 미안함을 표현하는 발화

사과 표현이 포함되어 있으면 apology를 우선한다.
물음표가 없어도 질문의 의미라면 question으로 분류한다.

예시:
언제부터 아프셨나요? -> question
다른 증상도 있으신가요 -> question
어디가 아프세요 -> question
잠시만 기다려 주세요 -> info
오천 원입니다 -> info
하루에 세 번 드세요 -> info
어서 오세요 -> info
안녕히 가세요 -> info
죄송합니다 -> apology
기다리게 해서 죄송해요 -> apology

설명이나 추가 문장 없이
question, info, apology 중 하나만 출력한다.
"""

class GeminiLanguage:
    
    def __init__(self, model=None):

        # Gemini 모델 설정
        self.model = model or os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        # API 키 불러오기
        api_key = os.getenv("GEMINI_API_KEY")

        self.client = None

        if api_key:
            self.client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=10000,
                    retry_options=types.HttpRetryOptions(
                        attempts=1
                    )
                )
            )
        else:
            print("[Language] API 키가 없습니다.")
            print("[Language] 대체 기능을 사용합니다.")

        # 기존 문장 변환 예시 불러오기
        self.sentences = {}

        path = ROOT / "data" / "sentences.json"

        with path.open(encoding="utf-8") as f:
            examples = json.load(f)

        for example in examples:
            key = tuple(sorted(example["words"]))
            self.sentences[key] = example["sentence"]

    
    # Gemini API 공통 호출 함수
    def _ask_gemini(self, system, user) -> str:

        if self.client is None:
            return ""

        start_time = time.perf_counter()

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=0.0,
                    max_output_tokens=200,
                    thinking_config=types.ThinkingConfig(
                        thinking_level="minimal"
                    )
                )
            )

            elapsed = time.perf_counter() - start_time
            print(f"[Language] Gemini 응답 시간: {elapsed:.2f}초")

            return (response.text or "").strip()

        except Exception as e:
            print(f"[Language] API 오류: {type(e).__name__}")
            print(f"[Language] 오류 코드: {getattr(e, 'code', None)}")
            return ""


    # 수어 단어 -> 자연스러운 한국어 문장
    def to_sentence(self, words: list[str]) -> str:

        if not words:
            return ""

        # 단어 리스트를 Gemini에 전달할 문자열로 변환
        user_input = json.dumps(
            words,
            ensure_ascii=False
        )

        # Gemini API 호출
        sentence = self._ask_gemini(
            SYSTEM_PROMPT,
            user_input
        )

        if sentence:

            sentence = (
                sentence.splitlines()[0]
                .strip()
                .strip('"')
            )

            if sentence:
                print("[Language] Gemini 변환 성공")
                return sentence

        # API 실패 시 대체 문장 변환
        print("[Language] 대체 문장 변환")

        return self._fallback_sentence(words)

    # 규칙 기반 대체 기능
    def _fallback_sentence(
        self, words: list[str]
    ) -> str:

        # 단독 시간 표현은 상황을 임의로 추측하지 않음
        if words == ["어제"]:
            return "어제요."

        if words == ["오늘"]:
            return "오늘이요."

        # 기존 sentences.json 활용
        key = tuple(sorted(words))

        if key in self.sentences:
            return self.sentences[key]

        # 추가 문장 변환 예시
        extra_sentences = {
            ("머리", "아프다"): "머리가 아파요.",
            ("목", "아프다"): "목이 아파요.",
            ("오늘", "배", "아프다"): "오늘 배가 아파요.",
            ("콧물",): "콧물이 나요.",
            ("열",): "열이 나요.",
            ("네",): "네.",
            ("아니요",): "아니요."
        }

        for keys, sentence in extra_sentences.items():

            if key == tuple(sorted(keys)):
                return sentence

        # 등록되지 않은 단어 조합은 그대로 반환
        return " ".join(words)

    
    # 약사 발화 의도 분류
    def classify_intent(self, text: str) -> Intent:

        if not text.strip():
            return Intent.INFO

        # LLM을 이용한 의도 분류
        result = self._ask_gemini(
            INTENT_PROMPT,
            text
        )

        result = result.strip().lower()
        result = result.strip("\"'.`")

        # Intent로 변환
        intent_map = {
            "question": Intent.QUESTION,
            "info": Intent.INFO,
            "apology": Intent.APOLOGY
        }

        if result in intent_map:
            print("[Language] Gemini 의도 분류 성공")
            return intent_map[result]

        # API 실패 또는 잘못된 응답 시 대체
        print("[Language] 조건문 기반 의도 분류")

        return self._fallback_intent(text)

    # 조건문 기반 대체 의도 분류
    def _fallback_intent(self, text: str) -> Intent:

        text = text.strip()

        # 사과 표현
        apology_words = (
            "죄송",
            "미안",
            "사과드립니다",
            "사과합니다"
        )

        if any(word in text for word in apology_words):
            return Intent.APOLOGY

        # 물음표 확인
        if "?" in text:
            return Intent.QUESTION

        # 문장 끝의 문장부호 제거
        text = text.rstrip(".!?。 ")

        # 질문형 어미 확인
        question_endings = (
            "나요",
            "까요",
            "니까",
            "신가요",
            "인가요",
            "세요",
            "어요",
            "아요"
        )

        question_words = (
            "언제",
            "어디",
            "어떻게",
            "어떤",
            "무엇",
            "뭐",
            "얼마나",
            "며칠",
            "몇",
            "왜"
        )

        # 질문형 어미
        if text.endswith(("나요", "까요", "니까", "신가요", "인가요")):
            return Intent.QUESTION

        # 물음표가 없는 질문
        if (
            text.endswith(question_endings)
            and any(word in text for word in question_words)
        ):
            return Intent.QUESTION

        # 나머지는 안내로 분류
        return Intent.INFO



# 문장 변환 및 의도 분류 테스트
if __name__ == "__main__":

    language = GeminiLanguage()

    print("\n===== 문장 변환 테스트 =====")

    test_words = [
        ["배", "아프다"],
        ["머리", "아프다", "어제"],
        ["콧물"]
    ]

    for words in test_words:
        sentence = language.to_sentence(words)

        print(f"입력: {words}")
        print(f"출력: {sentence}")
        print("-" * 40)

    print("\n===== 의도 분류 테스트 =====")

    test_texts = [
        "언제부터 아프셨나요?",
        "잠시만 기다려 주세요.",
        "죄송합니다."
    ]

    for text in test_texts:
        intent = language.classify_intent(text)

        print(f"입력: {text}")
        print(f"의도: {intent.value}")
        print("-" * 40)