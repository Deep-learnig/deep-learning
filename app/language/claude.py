import os
import json
from pathlib import Path

from anthropic import Anthropic, APIError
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


class ClaudeLanguage:

    def __init__(self, model=None):

        # Claude 모델 설정
        self.model = model or os.getenv(
            "ANTHROPIC_MODEL",
            "claude-opus-5-5"
        )

        # API 키 불러오기
        api_key = os.getenv("ANTHROPIC_API_KEY")

        self.client = None

        if api_key:
            self.client = Anthropic(
                api_key=api_key,
                timeout=10.0,
                max_retries=0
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

    # Claude API 공통 호출 함수
    def _ask_claude(self, system, user) -> str:

        if self.client is None:
            return ""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=200,
                system=system,
                messages=[
                    {
                        "role": "user",
                        "content": user
                    }
                ]
            )

            if response.stop_reason == "refusal":
                return ""

            result = "".join(
                block.text
                for block in response.content
                if block.type == "text"
            ).strip()

            return result

        except APIError as e:
            print(
                f"[Language] API 오류: "
                f"{type(e).__name__}"
            )
            return ""

    # 수어 단어 -> 자연스러운 한국어 문장
    def to_sentence(self, words: list[str]) -> str:

        if not words:
            return ""

        # 단어 리스트를 Claude에 전달할 문자열로 변환
        user_input = json.dumps(
            words,
            ensure_ascii=False
        )

        # Claude API 호출
        sentence = self._ask_claude(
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
                print("[Language] Claude 변환 성공")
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

    # 의도 분류: 다음 단계에서 구현 예정
    def classify_intent(self, text: str) -> Intent:
        return Intent.INFO


# 문장 변환 개별 실행 테스트
if __name__ == "__main__":

    language = ClaudeLanguage()

    test_words = [
        ["배", "아프다"],
        ["머리", "아프다", "어제"],
        ["목", "아프다"],
        ["오늘", "배", "아프다"],
        ["어제"],
        ["네", "열"],
        ["콧물"],
        ["열"],
        ["기다리다"],
        ["감사합니다"],
        []
    ]

    for words in test_words:

        sentence = language.to_sentence(words)

        print(f"입력: {words}")
        print(f"출력: {sentence}")
        print("-" * 40)
