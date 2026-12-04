"""모듈 사이의 약속. 바꾸려면 팀 전체 확인(PR) 필요."""
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol


class Intent(str, Enum):
    QUESTION = "question"  # 질문 -> 고개 갸우뚱
    INFO = "info"          # 안내 -> 끄덕임
    APOLOGY = "apology"    # 사과 -> 고개 숙임


@dataclass
class SignResult:
    words: list[str]    # 예: ["머리", "아프다", "어제"]
    confidence: float   # 0.0 ~ 1.0


class SignRecognizer(Protocol):
    def recognize_words(self) -> SignResult: ...
    def recognize_yes_no(self) -> Optional[bool]:
        """네=True, 아니요=False, 인식 실패=None"""
        ...


class Language(Protocol):
    def to_sentence(self, words: list[str]) -> str: ...
    def classify_intent(self, text: str) -> Intent: ...


class Speech(Protocol):
    def listen(self) -> str:
        """약사 말 한 문장. 못 들으면 빈 문자열"""
        ...
    def speak(self, text: str) -> None: ...


class Robot(Protocol):
    def gesture(self, intent: Intent) -> None: ...


class Screen(Protocol):
    def show(self, kind: str, text: str) -> None:
        """kind: robot | confirm | customer | pharmacist"""
        ...
