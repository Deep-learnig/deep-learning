"""AI Hub 키포인트 zip(OpenPose JSON, 영상보다 훨씬 작음)에서 목표 구간만 뽑아 학습 데이터로 저장.

영상 대신 키포인트만 받으므로 촬영자 1명 단어 데이터가 25GB -> 약 5GB.
OpenPose 점을 MediaPipe 순서로 맞춤: 손 21점은 순서가 같고, 포즈는 BODY_25/COCO의 코·어깨·팔꿈치·손목.
실행: python sign/data_prep/kp_extract.py [word|sen] ...   (키는 .env 의 AIHUB_APIKEY)
출력: data/npy/{단어}/kp_{영상}_{시작초}.npy (30, 98), data/npy/kp_done.json
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from config import CLIP_MARGIN_SEC, DATA_DIR, MIN_HAND_RATIO, N_POINTS, load_env  # noqa: E402
from features import hand_ratio, normalize, resample  # noqa: E402
from kp_zip import iter_zip  # noqa: E402
from stream_extract import ResumableStream, open_stream, zip_chunks_from_tar  # noqa: E402

OUT = DATA_DIR / "npy"
FPS = 30
OP_POSE = [0, 5, 2, 6, 3, 7, 4]  # MediaPipe [코, 왼어깨, 오른어깨, 왼팔꿈치, 오른팔꿈치, 왼손목, 오른손목]
STEM_RE = re.compile(r"(NIA_SL_(WORD|SEN)\d+_REAL(\d+)_[A-Z])")
KEYS = {"word": lambda s: 39600 if s == 1 else 39600 + s, "sen": lambda s: 39583 if s == 1 else 39583 + s}


def frame_points(js: dict) -> np.ndarray:
    """OpenPose 한 프레임 -> (N_POINTS, 2), 신뢰도 0인 점은 NaN"""
    p = js["people"]
    p = p[0] if isinstance(p, list) else p
    pts = np.full((N_POINTS, 2), np.nan, np.float32)

    def put(off, arr, idx):
        a = np.asarray(arr, np.float32).reshape(-1, 3)
        for j, i in enumerate(idx):
            if i < len(a) and a[i, 2] > 0:
                pts[off + j] = a[i, :2]
    put(0, p.get("hand_left_keypoints_2d", []), range(21))
    put(21, p.get("hand_right_keypoints_2d", []), range(21))
    put(42, p.get("pose_keypoints_2d", []), OP_POSE)
    return pts


def clip(frames: np.ndarray, start: float, end: float):
    a = max(0, int((start - CLIP_MARGIN_SEC) * FPS))
    b = min(len(frames), int((end + CLIP_MARGIN_SEC) * FPS) + 1)
    seg = frames[a:b]
    if len(seg) < 4 or hand_ratio(seg) < MIN_HAND_RATIO:
        return None
    return resample(normalize(seg))


def run(kind: str, signer: int, targets: list):
    key = str(KEYS[kind](signer))
    only = os.environ.get("SIGN_KP_WORDS")  # 예: "어제,열" -> 이 단어만, 끝난 zip도 다시 (완료 표시는 따로)
    if only:
        targets = [t for t in targets if t["word"] in only.split(",")]
    done_f = OUT / "kp_done" / (f"{key}_{only.replace(',', '_')}.json" if only else f"{key}.json")
    done_f.parent.mkdir(parents=True, exist_ok=True)
    if done_f.exists():
        print(key, "이미 처리함"); return
    by_stem = {}
    for t in targets:
        by_stem.setdefault(t["video"][:-4], []).append(t)
    todo, frames, cur = set(by_stem), {}, None
    info, t0 = {"kind": kind, "signer": signer, "saved": 0, "skipped": 0}, time.time()

    def flush(stem):
        arr = np.stack([frames[i] for i in sorted(frames)])
        for t in by_stem[stem]:
            seq = clip(arr, t["start"], t["end"])
            if seq is None:
                info["skipped"] += 1; continue
            d = OUT / t["word"]; d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"kp_{stem}_{t['start']:.2f}.npy", seq.reshape(len(seq), -1))  # (30, 98) 영상 데이터와 같게
            info["saved"] += 1
            print(f"[{key}] {t['word']} <- {stem}", flush=True)
        todo.discard(stem)

    stream = ResumableStream(lambda pos: open_stream(key, pos))
    import io
    chunks = zip_chunks_from_tar(io.BufferedReader(stream, 1 << 20))
    n = 0
    for name, data in iter_zip(chunks, want=lambda nm: (m := STEM_RE.search(nm)) and m.group(1) in todo):
        n += 1
        m = STEM_RE.search(name)
        if not m or not name.endswith(".json"):
            continue
        stem = m.group(1)
        if stem != cur:
            if cur in todo and frames:
                flush(cur)
            cur, frames = stem, {}
            if not todo:
                break
        if data is not None:
            idx = int(re.search(r"_(\d{12})_keypoints", name).group(1))
            frames[idx] = frame_points(json.loads(data))
        if n % 100000 == 0:
            print(f"[{key}] {n}개 지남 ({stem}, {(time.time() - t0) / 60:.0f}분, 남은 목표 {len(todo)})", flush=True)
    if cur in todo and frames:
        flush(cur)
    info["minutes"] = round((time.time() - t0) / 60, 1)
    info["missing"] = sorted(todo)
    done_f.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    print(f"[{key}] 완료: {info}", flush=True)


def selftest():
    js = {"people": {"pose_keypoints_2d": [float(i) for i in range(75)],
                     "hand_left_keypoints_2d": [1.0, 2.0, 0.9] * 21, "hand_right_keypoints_2d": [0.0] * 63}}
    p = frame_points(js)
    assert p.shape == (N_POINTS, 2) and p[0].tolist() == [1, 2] and np.isnan(p[21]).all()
    assert p[43].tolist() == [15, 16] and p[44].tolist() == [6, 7]  # 왼어깨=OpenPose 5, 오른어깨=2
    fr = np.stack([p] * 90)
    assert clip(fr, 1.0, 2.0).shape == (30, N_POINTS, 2)
    print("kp_extract self-check OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest(); sys.exit()
    load_env()
    # 사용: kp_extract.py word 1 2 3  (촬영자 지정, 없으면 1~16). 연결 하나가 느려서 프로세스 여러 개로 나눠 돌린다
    kind = sys.argv[1] if len(sys.argv) > 1 else "word"
    signers = [int(a) for a in sys.argv[2:]] or list(range(1, 17))
    targets = json.loads((HERE / "targets.json").read_text(encoding="utf-8"))
    for kind in [kind]:
        tag = "WORD" if kind == "word" else "SEN"
        for s in signers:
            ts = [t for t in targets if f"{tag}" in t["video"] and f"_REAL{s:02d}_" in t["video"]
                  and t["word"] in (os.environ.get("SIGN_KP_WORDS") or t["word"]).split(",")]
            if ts:
                for attempt in range(3):
                    try:
                        run(kind, s, ts); break
                    except Exception as e:  # noqa: BLE001
                        print(f"[{kind} {s}] 실패 {attempt + 1}/3: {e}", flush=True); time.sleep(20)
