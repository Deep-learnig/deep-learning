"""Phase 4: 웹캠 -> MediaPipe -> 단어 구간 분리 -> 분류 (현재 state의 허용 어휘만).

실행 (디버그 화면): python sign/realtime/live.py --state SYMPTOM
점검 (웹캠 없이):   python sign/realtime/live.py --selftest
q 키로 종료. 화면: 웹캠, 손 키포인트, 인식 단어, 신뢰도.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

SIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIGN))
from config import (CAMERA_INDEX, CONF_THRESHOLD, HAND_DOWN_Y, MIN_WORD_FRAMES,  # noqa: E402
                    N_POINTS, SENTENCE_END_SEC, STATE_VOCAB, STILL_SPEED, WORD_PAUSE_SEC)
from features import normalize, resample  # noqa: E402

WRISTS = (0, 21)  # 왼손/오른손 0번 점 = 손목


class Segmenter:
    """정규화된 프레임을 하나씩 넣으면 ("word", (T,N,2)) / ("sentence_end", None) 이벤트를 돌려준다.
    - 손이 화면 아래로 내려가거나(안 보이거나) WORD_PAUSE_SEC 멈추면 단어 끝
    - 손을 SENTENCE_END_SEC 내리고 있으면 문장 끝 (단어가 하나 이상 있을 때만)"""

    def __init__(self):
        self.frames, self.prev, self.still, self.down, self.words = [], None, 0.0, 0.0, 0

    def _wrist(self, f):
        ws = [f[i] for i in WRISTS if np.any(f[i] != 0) and f[i][1] < HAND_DOWN_Y]
        return np.mean(ws, axis=0) if ws else None

    def _end_word(self):
        seg, self.frames = self.frames, []
        if len(seg) >= MIN_WORD_FRAMES:
            self.words += 1
            return [("word", np.stack(seg))]
        return []

    def push(self, f: np.ndarray, dt: float):
        w = self._wrist(f)
        if w is None:  # 손 내림
            ev = self._end_word() if self.frames else []
            self.prev, self.still = None, 0.0
            self.down += dt
            if self.down >= SENTENCE_END_SEC and self.words:
                self.words = 0
                ev.append(("sentence_end", None))
            return ev
        self.down = 0.0
        moving = self.prev is None or np.linalg.norm(w - self.prev) >= STILL_SPEED
        self.prev = w
        if moving:
            self.still = 0.0
            self.frames.append(f)
            return []
        self.still += dt
        if self.frames:
            self.frames.append(f)
            if self.still >= WORD_PAUSE_SEC:
                return self._end_word()
        return []


def classify(model, labels, seg: np.ndarray, state: str):
    """허용 어휘에 대해서만 softmax 다시 계산. -> (단어 또는 None, 신뢰도)"""
    import torch
    allowed = [i for i, w in enumerate(labels) if w in STATE_VOCAB[state]]
    if not allowed:
        return None, 0.0
    x = torch.from_numpy(resample(seg).reshape(1, len(resample(seg)), -1).astype(np.float32))
    with torch.no_grad():
        logits = model(x)[0, allowed]
    p = torch.softmax(logits, 0)
    k = int(p.argmax())
    conf = float(p[k])
    return (labels[allowed[k]] if conf >= CONF_THRESHOLD else None), conf


class LiveRecognizer:
    def __init__(self, show=True):
        import cv2
        from features import make_landmarker
        from model import load_model
        self.cv2 = cv2
        self.model, self.labels = load_model()
        self.lm = make_landmarker()
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.show, self.t0 = show, time.time()
        self.font = None

    def _draw(self, frame, raw, lines):
        cv2 = self.cv2
        h, w = frame.shape[:2]
        for x, y in raw[:42]:
            if not np.isnan(x):
                cv2.circle(frame, (int(x * h), int(y * h)), 3, (0, 255, 0), -1)  # raw x는 w/h 보정됨
        frame = cv2.flip(frame, 1)  # 화면 표시만 거울 모드. 인식에는 원본 사용
        try:
            from PIL import Image, ImageDraw, ImageFont
            self.font = self.font or ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 28)
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(img)
            for i, s in enumerate(lines):
                d.text((10, 10 + 34 * i), s, font=self.font, fill=(255, 255, 0))
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        except OSError:  # 한글 폰트 없음
            for i, s in enumerate(lines):
                cv2.putText(frame, s.encode("ascii", "replace").decode(), (10, 30 + 30 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("sign debug", frame)
        return cv2.waitKey(1) & 0xFF

    def recognize_sentence(self, state: str, timeout=60.0, on_retry=None):
        """문장 끝(손 2초 내림)까지 -> [(단어, 신뢰도), ...]. 신뢰도 낮은 단어는 버리고 on_retry() 호출"""
        import mediapipe as mp
        from features import raw_points
        cv2 = self.cv2
        seg, words, last = Segmenter(), [], time.time()
        msg = f"[{state}] 수어를 해주세요"
        start = time.time()
        while time.time() - start < timeout:
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError(f"웹캠 {CAMERA_INDEX}번을 열 수 없어요")
            now = time.time()
            h, w = frame.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            raw = raw_points(self.lm.detect_for_video(img, int((now - self.t0) * 1000)), w, h)
            f = normalize(raw[None])[0]
            for kind, s in seg.push(f, now - last):
                if kind == "sentence_end":
                    return words
                word, conf = classify(self.model, self.labels, s, state)
                if word is None:
                    msg = f"다시 해주세요 (신뢰도 {conf:.2f})"
                    if on_retry:
                        on_retry()
                else:
                    words.append((word, conf))
                    msg = f"인식: {word} ({conf:.2f})"
            last = now
            if self.show:
                lines = [msg, "단어: " + " ".join(f"{w}({c:.2f})" for w, c in words),
                         f"녹화 중: {len(seg.frames)}프레임" if seg.frames else ""]
                if self._draw(frame, raw, lines) == ord("q"):
                    break
        return words

    def close(self):
        self.cap.release()
        self.lm.close()
        if self.show:
            self.cv2.destroyAllWindows()


def selftest():
    def frame(y, x=0.0):
        f = np.zeros((N_POINTS, 2), np.float32)
        f[0] = (x, y)
        return f
    dt, s, ev = 1 / 30, Segmenter(), []
    for i in range(20):                      # 움직이며 단어 1
        ev += s.push(frame(0.5, i * 0.05), dt)
    for _ in range(20):                      # 0.66초 멈춤 -> 단어 끝
        ev += s.push(frame(0.5, 1.0), dt)
    for i in range(15):                      # 단어 2
        ev += s.push(frame(0.5, 1 + i * 0.05), dt)
    for _ in range(30):                      # 손 내림 1초 -> 단어 끝, 문장은 아직
        ev += s.push(frame(2.0), dt)
    assert [k for k, _ in ev] == ["word", "word"], [k for k, _ in ev]
    for _ in range(40):                      # 계속 내림 -> 2초 넘으면 문장 끝
        ev += s.push(np.zeros((N_POINTS, 2), np.float32), dt)
    assert [k for k, _ in ev] == ["word", "word", "sentence_end"], [k for k, _ in ev]
    assert len(ev[0][1]) >= 20
    for i in range(3):                       # 너무 짧은 움직임은 무시
        s.push(frame(0.5, i * 0.1), dt)
    assert s.push(frame(2.0), dt) == []

    import torch
    from model import SignGRU
    labels = ["머리", "배", "네", "아니요"]
    m = SignGRU(len(labels)).eval()
    with torch.no_grad():
        m.head[1].bias[:] = torch.tensor([0, 0, 5.0, 0])  # 항상 "네"가 높게
    assert classify(m, labels, np.zeros((25, N_POINTS, 2), np.float32), "CONFIRM")[0] == "네"
    w, c = classify(m, labels, np.zeros((25, N_POINTS, 2), np.float32), "SYMPTOM")  # 네는 허용 안 됨
    assert w is None and c < CONF_THRESHOLD, (w, c)  # 머리/배 50:50 -> 0.6 미만이라 버림
    print("live self-check OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="SYMPTOM", choices=list(STATE_VOCAB))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        r = LiveRecognizer()
        try:
            print(r.recognize_sentence(a.state, timeout=600))
        finally:
            r.close()
