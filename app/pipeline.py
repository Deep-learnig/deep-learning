"""메인 루프: 대기 -> 인사 -> (수어 -> 문장 -> 확인 -> 음성 -> 약사 말 자막+몸짓) 반복 -> 끝 인사"""
from app.interfaces import Language, Robot, Screen, SignRecognizer, Speech

START_PHRASE = "어서오세요"
END_PHRASES = ("안녕히 가세요", "안녕히가세요")
GREETING = "안녕하세요. 수어를 보여주시면 약사님께 전달해 드릴게요."
RETRY = "다시 한 번 해주세요."
GOODBYE = "이용해 주셔서 감사합니다. 안녕히 가세요."
GIVE_UP = "인식이 어려워요. 글로 적어서 보여주세요."

MIN_CONFIDENCE = 0.6
MAX_RETRY = 3


def _norm(text: str) -> str:
    return text.replace(" ", "")


class Pipeline:
    def __init__(self, sign: SignRecognizer, language: Language,
                 speech: Speech, robot: Robot, screen: Screen):
        self.sign, self.language, self.speech = sign, language, speech
        self.robot, self.screen = robot, screen

    def announce(self, text: str) -> None:
        """로봇이 직접 말하는 안내 멘트 (자막 함께)"""
        self.screen.show("robot", text)
        self.speech.speak(text)

    def wait_for_start(self, max_tries: int = 100) -> bool:
        return any(_norm(START_PHRASE) in _norm(self.speech.listen())
                   for _ in range(max_tries))

    def get_confirmed_sentence(self) -> str | None:
        """손님이 '네'로 확정한 문장만 반환. 확정 전에는 약사에게 말하지 않음."""
        for _ in range(MAX_RETRY):
            result = self.sign.recognize_words()
            if result.words and result.confidence >= MIN_CONFIDENCE:
                sentence = self.language.to_sentence(result.words)
                self.screen.show("confirm", f"{sentence}  (네/아니요)")
                if self.sign.recognize_yes_no() is True:
                    return sentence
            self.announce(RETRY)
        return None

    def handle_pharmacist(self) -> bool:
        """약사 말 자막 + 몸짓. 대화를 끝내야 하면 False"""
        text = self.speech.listen()
        if not text:
            return True
        self.screen.show("pharmacist", text)
        if any(_norm(p) in _norm(text) for p in END_PHRASES):
            return False
        self.robot.gesture(self.language.classify_intent(text))
        return True

    def run(self, max_turns: int = 10) -> None:
        if not self.wait_for_start():
            return
        self.announce(GREETING)
        for _ in range(max_turns):
            sentence = self.get_confirmed_sentence()
            if sentence is None:
                self.announce(GIVE_UP)
                break
            self.screen.show("customer", sentence)
            self.speech.speak(sentence)
            if not self.handle_pharmacist():
                break
        self.announce(GOODBYE)
