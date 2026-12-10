"""MediaPipe 키포인트 추출 + 정규화. 학습 데이터 추출과 실시간 인식이 반드시 이 파일을 같이 쓴다.

주의: 실시간에서도 원본(좌우 반전 안 한) 프레임을 넣을 것. 화면 표시용으로만 반전.
"""
from pathlib import Path
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (HolisticLandmarker, HolisticLandmarkerOptions,
                                           RunningMode)

from config import (CLIP_MARGIN_SEC, HOLISTIC_MODEL_URL, MIN_HAND_RATIO, N_POINTS, POSE_IDX,
                    SEQ_LEN)

MODEL_PATH = Path(__file__).with_name("holistic_landmarker.task")
L_SH, R_SH = 1 + 42, 2 + 42  # POSE_IDX 안에서 어깨(11, 12)의 위치


def make_landmarker(mode=RunningMode.VIDEO) -> HolisticLandmarker:
    if not MODEL_PATH.exists():
        urllib.request.urlretrieve(HOLISTIC_MODEL_URL, MODEL_PATH)
    opts = HolisticLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
                                     running_mode=mode)
    return HolisticLandmarker.create_from_options(opts)


def raw_points(result, w: int, h: int) -> np.ndarray:
    """(N_POINTS, 2). 왼손 21, 오른손 21, 포즈 7. 못 잡은 점은 NaN. x는 화면 비율 보정."""
    pts = np.full((N_POINTS, 2), np.nan, np.float32)
    for off, lms in ((0, result.left_hand_landmarks), (21, result.right_hand_landmarks)):
        if lms:
            pts[off:off + 21] = [(p.x, p.y) for p in lms]
    if result.pose_landmarks:
        pts[42:] = [(result.pose_landmarks[i].x, result.pose_landmarks[i].y) for i in POSE_IDX]
    pts[:, 0] *= w / h
    return pts


def normalize(seq: np.ndarray) -> np.ndarray:
    """(T, N_POINTS, 2) -> 어깨 중심 원점, 어깨 너비 1. NaN은 0."""
    out = np.zeros_like(seq)
    for t, f in enumerate(seq):
        ls, rs = f[L_SH], f[R_SH]
        width = np.linalg.norm(ls - rs)
        if np.isnan(width) or width < 1e-6:
            continue  # 포즈를 못 잡은 프레임은 전부 0
        out[t] = (f - (ls + rs) / 2) / width
    return np.nan_to_num(out, nan=0.0)


def hand_ratio(seq: np.ndarray) -> float:
    """손이 하나라도 잡힌 프레임 비율"""
    hands = seq[:, :42]
    return float(np.mean(~np.isnan(hands).all(axis=(1, 2)))) if len(seq) else 0.0


def resample(seq: np.ndarray, n: int = SEQ_LEN) -> np.ndarray:
    """가장 가까운 프레임으로 길이 맞춤 (0으로 채운 손이 보간으로 섞이지 않게)"""
    idx = np.round(np.linspace(0, len(seq) - 1, n)).astype(int)
    return seq[idx]


def video_to_raw(path, start=None, end=None) -> np.ndarray:
    """영상의 [start-margin, end+margin] 초 구간 -> (T, N_POINTS, 2) raw (NaN 포함)"""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    t0 = max(0.0, (start or 0) - CLIP_MARGIN_SEC)
    t1 = (end + CLIP_MARGIN_SEC) if end is not None else float("inf")
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    frames, i = [], 0
    with make_landmarker() as lm:
        while True:
            ok, frame = cap.read()
            t = t0 + i / fps
            if not ok or t > t1:
                break
            h, w = frame.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(raw_points(lm.detect_for_video(img, int(i * 1000 / fps)), w, h))
            i += 1
    cap.release()
    return np.array(frames, np.float32).reshape(-1, N_POINTS, 2)


def video_to_seq(path, start=None, end=None):
    """(SEQ_LEN, N_POINTS*2) 또는 손이 거의 안 보이면 None"""
    raw = video_to_raw(path, start, end)
    if hand_ratio(raw) < MIN_HAND_RATIO:
        return None
    return resample(normalize(raw)).reshape(SEQ_LEN, -1)


if __name__ == "__main__":
    # 자체 점검: 정규화/리샘플 (영상 없이)
    f = np.full((N_POINTS, 2), np.nan, np.float32)
    f[L_SH], f[R_SH] = (1.0, 1.0), (3.0, 1.0)
    f[0] = (2.0, 2.0)  # 왼손 첫 점: 어깨 중심(2,1)에서 아래로 1 -> (0, 0.5)
    n = normalize(np.stack([f, f]))
    assert np.allclose(n[0, L_SH], (-0.5, 0)) and np.allclose(n[0, 0], (0, 0.5)), n[0, :1]
    assert n[0, 21:42].sum() == 0  # 오른손 없음 -> 0
    assert hand_ratio(np.stack([f, np.full_like(f, np.nan)])) == 0.5
    assert resample(np.arange(10)[:, None], 4).ravel().tolist() == [0, 3, 6, 9]
    print("features self-check OK")
