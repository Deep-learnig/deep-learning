import unittest

from app.interfaces import Intent
from app.language.dummy import DummyLanguage
from app.pipeline import Pipeline
from app.sign.dummy import DummySign


class Rec:
    def __init__(self, lines=()):
        self.lines, self.spoken, self.gestures = iter(lines), [], []
    def listen(self): return next(self.lines, "")
    def speak(self, t): self.spoken.append(t)
    def gesture(self, i): self.gestures.append(i)
    def show(self, k, t): pass


def make(scenario, rec):
    return Pipeline(DummySign(scenario), DummyLanguage(), rec, rec, rec)


class PipelineTest(unittest.TestCase):
    def test_rejected_sentence_is_never_spoken(self):
        rec = Rec(["어서 오세요", "안녕히 가세요"])
        make({"sign_words": [{"words": ["배", "아프다"], "confidence": 0.9},
                             {"words": ["약", "주세요"], "confidence": 0.9}],
              "yes_no": [False, True]}, rec).run()
        self.assertNotIn("배 아프다", rec.spoken)
        self.assertIn("약 주세요", rec.spoken)

    def test_low_confidence_gives_up(self):
        rec = Rec()
        p = make({"sign_words": [{"words": ["약"], "confidence": 0.1}] * 3, "yes_no": []}, rec)
        self.assertIsNone(p.get_confirmed_sentence())

    def test_intent(self):
        lang = DummyLanguage()
        self.assertEqual(lang.classify_intent("열도 있으신가요?"), Intent.QUESTION)
        self.assertEqual(lang.classify_intent("죄송합니다"), Intent.APOLOGY)
        self.assertEqual(lang.classify_intent("식후에 드세요"), Intent.INFO)


if __name__ == "__main__":
    unittest.main()
