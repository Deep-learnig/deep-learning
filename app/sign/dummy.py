"""담당: 임수종. 실제 웹캠 인식기로 교체 (같은 메서드 유지)."""
from app.interfaces import SignResult


class DummySign:
    def __init__(self, scenario: dict):
        self._words = iter(scenario["sign_words"])
        self._answers = iter(scenario["yes_no"])

    def recognize_words(self) -> SignResult:
        item = next(self._words, {"words": [], "confidence": 0.0})
        return SignResult(item["words"], item["confidence"])

    def recognize_yes_no(self):
        return next(self._answers, None)
