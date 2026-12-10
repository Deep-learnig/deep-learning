"""담당: 임수종. 실제 웹캠 수어 인식기 (구현은 app/sign/kslr, 사용법은 kslr/README.md). DummySign과 같은 메서드."""
import sys
from pathlib import Path
from typing import Optional

from app.interfaces import SignResult

sys.path.insert(0, str(Path(__file__).parent / "kslr"))


class WebcamSign:
    def __init__(self, show: bool = False, timeout: float = 60.0):
        from realtime.live import LiveRecognizer  # mediapipe/torch/opencv 필요 (kslr/requirements.txt)
        self.live, self.timeout = LiveRecognizer(show=show), timeout

    def recognize_words(self) -> SignResult:
        words = self.live.recognize_sentence("ALL", timeout=self.timeout)
        if not words:
            return SignResult([], 0.0)
        return SignResult([w for w, _ in words], round(sum(c for _, c in words) / len(words), 2))

    def recognize_yes_no(self) -> Optional[bool]:
        words = self.live.recognize_sentence("CONFIRM", timeout=self.timeout)
        return (words[-1][0] == "네") if words else None
