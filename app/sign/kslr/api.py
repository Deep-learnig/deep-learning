"""Phase 6: 다른 모듈이 부르는 함수. 반환 형식은 팀 합의라 바꾸지 말 것.

    from sign.api import recognize      (또는 sys.path에 sign/ 추가 후 from api import recognize)
    recognize("SYMPTOM") -> {"state": "SYMPTOM", "gloss": ["머리", "아프다"], "sentence": "머리가 아파요", "confidence": 0.87}

환경변수
    SIGN_MOCK=1   웹캠 없이 sign/mock/{state}.json 반환
    SIGN_DEBUG=1  디버그 화면(웹캠, 키포인트, 인식 단어, 신뢰도) 표시
인식된 단어가 없으면(시간 초과, 전부 신뢰도 미달) gloss=[], sentence="", confidence=0.0
"""
import json
import os
import sys
from pathlib import Path

SIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(SIGN))
from config import STATE_VOCAB  # noqa: E402

MOCK_DIR = SIGN / "mock"
_live = None


def recognize(state: str, timeout: float = 60.0, on_retry=None) -> dict:
    """on_retry: 신뢰도 0.6 미만으로 단어를 버릴 때마다 호출 ("다시 해주세요" 안내용, 선택)"""
    if state not in STATE_VOCAB:
        raise ValueError(f"모르는 state: {state} (가능: {list(STATE_VOCAB)})")
    if os.environ.get("SIGN_MOCK") == "1":
        return json.loads((MOCK_DIR / f"{state}.json").read_text(encoding="utf-8"))

    global _live
    from translate.translate import to_sentence
    if _live is None:
        from realtime.live import LiveRecognizer
        _live = LiveRecognizer(show=os.environ.get("SIGN_DEBUG") == "1")
    words = _live.recognize_sentence(state, timeout=timeout, on_retry=on_retry)
    gloss = [w for w, _ in words]
    conf = round(sum(c for _, c in words) / len(words), 2) if words else 0.0
    return {"state": state, "gloss": gloss, "sentence": to_sentence(state, gloss), "confidence": conf}


if __name__ == "__main__":
    print(json.dumps(recognize(sys.argv[1] if len(sys.argv) > 1 else "SYMPTOM"), ensure_ascii=False))
