"""연동 담당: 실제 인식기가 실패하면 시나리오 더미로 자동 전환 (시연이 멈추지 않게)."""
from app.interfaces import SignResult
from app.sign.dummy import DummySign


class SafeSign:
    def __init__(self, primary, scenario: dict, log=print):
        self.primary, self.scenario, self.log = primary, scenario, log
        self.fallback = None   # 전환 후 DummySign
        self.confirmed = 0     # 손님이 '네'로 확정한 문장 수 (더미를 이어서 시작하기 위함)

    def _switch(self, why: Exception) -> None:
        self.log(f"[연동] 수어 인식 실패 -> 더미로 전환: {why!r}")
        self.fallback = DummySign(self.scenario)
        for _ in range(self.confirmed):  # 이미 끝난 턴은 건너뜀
            self.fallback.recognize_words()
            self.fallback.recognize_yes_no()

    def recognize_words(self) -> SignResult:
        if self.fallback is None:
            try:
                return self.primary.recognize_words()
            except Exception as e:  # noqa: BLE001
                self._switch(e)
        return self.fallback.recognize_words()

    def recognize_yes_no(self):
        if self.fallback is None:
            try:
                answer = self.primary.recognize_yes_no()
                if answer is True:
                    self.confirmed += 1
                return answer
            except Exception as e:  # noqa: BLE001
                self._switch(e)
        return self.fallback.recognize_yes_no()
