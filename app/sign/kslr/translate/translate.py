"""Phase 5: 글로스(단어 목록) + state -> 자연스러운 존댓말 한 문장.

LLM 제공자: config.LLM_PROVIDER (anthropic | openai | none). 키는 프로젝트 루트 .env 에서 읽는다.
LLM 호출이 실패하면 단어를 이어 붙인 문장으로 대체.
점검: python sign/translate/translate.py --selftest   (LLM 없이)
      python sign/translate/translate.py WHEN 어제      (실제 LLM 호출)
"""
import os
import sys
from pathlib import Path

SIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIGN))
import config  # noqa: E402

STATE_HINT = {
    "SYMPTOM": "약사가 '어서 오세요'라고 했고, 손님이 어디가 아픈지 말하는 중",
    "WHEN": "약사가 '언제부터 아프셨나요?'라고 물었고, 손님이 아프기 시작한 때를 답하는 중",
    "EXTRA_YN": "약사가 '다른 증상이 있으신가요?'라고 물었고, 손님이 네/아니요로 답하는 중",
    "EXTRA": "손님이 추가 증상을 말하는 중",
    "CONFIRM": "로봇이 손님 문장을 확인했고, 손님이 맞는지 네/아니요로 답하는 중",
    "END": "약사가 가격을 말했고, 손님이 인사하는 중",
}
SYSTEM = (
    "너는 약국에서 청각장애인 손님의 한국수어 단어(글로스)를 약사에게 전할 한국어 문장으로 바꾼다.\n"
    "규칙:\n"
    "1. 손님이 약사에게 하는 말로, 자연스러운 존댓말(해요체) 한 문장만 출력한다.\n"
    "2. 글로스에 없는 내용(증상, 시간, 부위, 정도, 요청)은 절대 추가하지 않는다.\n"
    "3. 대화 상황에 맞게 조사와 어미만 붙인다. 예: 상황=언제부터 아팠는지 답함, 글로스=[어제] -> 어제부터 아팠어요\n"
    "4. 설명, 따옴표, 줄바꿈 없이 문장만 출력한다."
)


def load_env():
    p = SIGN.parent / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def fallback(gloss: list[str]) -> str:
    return " ".join(gloss) + ("요" if gloss and not gloss[-1].endswith("다") else "")


def _user_msg(state, gloss):
    return f"상황: {STATE_HINT.get(state, state)}\n글로스: [{', '.join(gloss)}]"


def _anthropic(state, gloss):
    import anthropic
    client = anthropic.Anthropic(timeout=10.0)
    r = client.messages.create(
        model=config.LLM_MODEL["anthropic"], max_tokens=200, system=SYSTEM,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": _user_msg(state, gloss)}])
    if r.stop_reason == "refusal":
        raise RuntimeError("refusal")
    return "".join(b.text for b in r.content if b.type == "text")


def _openai(state, gloss):
    from openai import OpenAI
    r = OpenAI(timeout=10.0).chat.completions.create(
        model=config.LLM_MODEL["openai"],
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": _user_msg(state, gloss)}])
    return r.choices[0].message.content or ""


PROVIDERS = {"anthropic": _anthropic, "openai": _openai}


def to_sentence(state: str, gloss: list[str], provider: str | None = None) -> str:
    if not gloss:
        return ""
    provider = provider or config.LLM_PROVIDER
    if provider in PROVIDERS:
        load_env()
        try:
            s = PROVIDERS[provider](state, gloss).strip().splitlines()[0].strip().strip('"')
            if s:
                return s
        except Exception as e:  # noqa: BLE001 - 어떤 실패든 대체 문장으로
            print(f"[translate] LLM 실패, 단어 이어 붙임으로 대체: {e}", file=sys.stderr)
    return fallback(gloss)


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        assert to_sentence("WHEN", ["어제"], provider="none") == "어제요"
        assert to_sentence("SYMPTOM", ["머리", "아프다"], provider="none") == "머리 아프다"
        assert to_sentence("SYMPTOM", [], provider="none") == ""
        PROVIDERS["boom"] = lambda s, g: 1 / 0
        assert to_sentence("SYMPTOM", ["배", "아프다"], provider="boom") == "배 아프다"  # 실패 -> 대체
        print("translate self-check OK")
    else:
        print(to_sentence(sys.argv[1], sys.argv[2:]))
