import unittest

from app.sign.safe import SafeSign
from app.interfaces import SignResult

SCENARIO = {"sign_words": [{"words": ["배", "아프다"], "confidence": 0.9},
                           {"words": ["어제"], "confidence": 0.9},
                           {"words": ["네", "열"], "confidence": 0.9}],
            "yes_no": [True, True, True]}


class Flaky:
    """첫 턴은 정상, 두 번째 턴에서 예외"""
    def __init__(self): self.n = 0
    def recognize_words(self):
        self.n += 1
        if self.n > 1:
            raise RuntimeError("camera")
        return SignResult(["머리", "아프다"], 0.9)
    def recognize_yes_no(self): return True


class SafeSignTest(unittest.TestCase):
    def test_falls_back_and_continues_from_same_turn(self):
        s = SafeSign(Flaky(), SCENARIO, log=lambda *_: None)
        self.assertEqual(s.recognize_words().words, ["머리", "아프다"])
        self.assertTrue(s.recognize_yes_no())            # 1턴 확정
        self.assertEqual(s.recognize_words().words, ["어제"])  # 더미가 2턴부터 이어감


if __name__ == "__main__":
    unittest.main()
