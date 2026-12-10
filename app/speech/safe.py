"""연동 담당: 마이크/스피커 오류가 나도 시연이 멈추지 않게 감싼다."""


class SafeSpeech:
    def __init__(self, primary, log=print):
        self.primary, self.log = primary, log

    def listen(self) -> str:
        try:
            return self.primary.listen() or ""
        except Exception as e:  # noqa: BLE001
            self.log(f"[연동] 음성 인식 오류(무시하고 계속): {e!r}")
            return ""

    def speak(self, text: str) -> None:
        try:
            self.primary.speak(text)
        except Exception as e:  # noqa: BLE001
            self.log(f"[연동] 음성 출력 오류(자막만 표시): {e!r}")
