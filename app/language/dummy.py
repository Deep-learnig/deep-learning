"""담당: 음성·언어. 문장 변환/의도 분류를 LLM 등으로 교체."""
import json
from pathlib import Path

from app.interfaces import Intent

DATA = Path(__file__).resolve().parents[2] / "data"


class DummyLanguage:
    def __init__(self):
        rows = json.loads((DATA / "sentences.json").read_text(encoding="utf-8"))
        self._table = {frozenset(r["words"]): r["sentence"] for r in rows}

    def to_sentence(self, words: list[str]) -> str:
        return self._table.get(frozenset(words), " ".join(words))

    def classify_intent(self, text: str) -> Intent:
        if any(k in text for k in ("죄송", "미안")):
            return Intent.APOLOGY
        if text.rstrip().endswith(("?", "까요", "나요", "세요?")):
            return Intent.QUESTION
        return Intent.INFO
