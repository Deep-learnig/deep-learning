"""담당: 음성·언어. STT/TTS로 교체. 약사 말은 3초 안에 자막 표시가 목표."""


class DummySpeech:
    def __init__(self, scenario: dict):
        self._lines = iter(scenario["pharmacist"])

    def listen(self) -> str:
        return next(self._lines, "")

    def speak(self, text: str) -> None:
        print(f"  [TTS] {text}")
