import unittest

from app.speech.safe import SafeSpeech


class Broken:
    def listen(self): raise RuntimeError("mic")
    def speak(self, t): raise RuntimeError("speaker")


class SafeSpeechTest(unittest.TestCase):
    def test_errors_do_not_propagate(self):
        s = SafeSpeech(Broken(), log=lambda *_: None)
        self.assertEqual(s.listen(), "")
        s.speak("안녕하세요")  # 예외 없이 통과


if __name__ == "__main__":
    unittest.main()
