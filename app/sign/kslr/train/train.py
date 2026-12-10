"""Phase 3: data/npy/{단어}/*.npy 로 GRU 단어 분류기 학습. 촬영자 기준 train/val 분리.

실행: python sign/train/train.py              -> sign/train/model.pt, sign/train/report.txt
      python sign/train/train.py --synthetic  (가짜 데이터로 코드 점검, 진짜 모델은 안 덮어씀)
"""
import argparse
import random
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

SIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIGN))
from config import MIRROR_SAFE, N_POINTS, POSE_IDX, SEQ_LEN, VAL_RATIO, VOCAB  # noqa: E402
from model import MODEL_PATH, SignGRU  # noqa: E402

DATA = SIGN.parent / "data" / "npy"
# 좌우 반전 시 맞바꿀 점: 왼손<->오른손, 포즈 좌우 쌍(11<->12, 13<->14, 15<->16)
_POSE_SWAP = {POSE_IDX.index(a): POSE_IDX.index(b) for a, b in
              [(11, 12), (12, 11), (13, 14), (14, 13), (15, 16), (16, 15)]}
MIRROR_PERM = (list(range(21, 42)) + list(range(21)) +
               [42 + _POSE_SWAP.get(i, i) for i in range(len(POSE_IDX))])


def signer_of(path: Path) -> str:
    m = re.search(r"_REAL(\d+)", path.name)
    if m:
        return f"aihub{m.group(1)}"
    return "custom_" + path.stem.split("_")[1]  # custom_{촬영자}_{번호}


def load(data_dir: Path):
    xs, ys, signers = [], [], []
    labels = [w for w in VOCAB if any((data_dir / w).glob("*.npy"))]
    for li, w in enumerate(labels):
        for p in sorted((data_dir / w).glob("*.npy")):
            a = np.load(p).astype(np.float32)
            xs.append(a.reshape(len(a), -1))  # (30, 49, 2) 로 저장된 것도 (30, 98) 로
            ys.append(li)
            signers.append(signer_of(p))
    return np.stack(xs), np.array(ys), np.array(signers), labels


def split_by_signer(signers, seed=0):
    uniq = sorted({str(s) for s in signers})
    random.Random(seed).shuffle(uniq)
    n_val = max(1, round(len(uniq) * VAL_RATIO))
    val = set(uniq[:n_val])
    is_val = np.array([s in val for s in signers])
    return ~is_val, is_val, sorted(val)


def augment(x: np.ndarray, label: str) -> np.ndarray:
    """x: (SEQ_LEN, N_POINTS*2). 0인 점(못 잡은 점)은 계속 0으로 둔다."""
    p = x.reshape(SEQ_LEN, N_POINTS, 2).copy()
    mask = np.any(p != 0, axis=2, keepdims=True)
    if label in MIRROR_SAFE and random.random() < 0.5:
        p = p[:, MIRROR_PERM]
        p[..., 0] *= -1
        mask = mask[:, MIRROR_PERM]
    a = np.radians(random.uniform(-10, 10))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    p = p @ rot.T * random.uniform(0.9, 1.1)
    p += np.random.normal(0, 0.01, p.shape).astype(np.float32)
    lo, hi = random.uniform(0, 3), random.uniform(SEQ_LEN - 4, SEQ_LEN - 1)  # 시간 늘이기/줄이기
    idx = np.clip(np.round(np.linspace(lo, hi, SEQ_LEN)).astype(int), 0, SEQ_LEN - 1)
    return (p * mask)[idx].reshape(SEQ_LEN, -1)


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(x)).argmax(1).numpy()
    return pred, float((pred == y).mean()) if len(y) else 0.0


def report(pred, y, labels):
    lines = ["단어별 정확도 (val):"]
    for i, w in enumerate(labels):
        m = y == i
        if m.any():
            lines.append(f"  {w:6s} {(pred[m] == i).mean():.2f}  ({m.sum()}개)")
    lines.append("\nconfusion matrix (행=정답, 열=예측):")
    lines.append("       " + " ".join(f"{w[:3]:>4s}" for w in labels))
    cm = np.zeros((len(labels), len(labels)), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    for i, w in enumerate(labels):
        lines.append(f"{w[:4]:6s} " + " ".join(f"{v:4d}" for v in cm[i]))
    return "\n".join(lines)


def train(data_dir: Path, out: Path, epochs=80, seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    x, y, signers, labels = load(data_dir)
    tr, va, val_signers = split_by_signer(signers, seed)
    print(f"단어 {len(labels)}개 {labels}\n샘플 train {tr.sum()} / val {va.sum()}, val 촬영자 {val_signers}")
    model = SignGRU(len(labels))
    counts = np.bincount(y[tr], minlength=len(labels)).clip(min=1)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / counts / len(labels), dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xtr, ytr = x[tr], y[tr]
    best = -1.0
    for ep in range(epochs):
        model.train()
        order = np.random.permutation(len(xtr))
        for i in range(0, len(order), 32):
            b = order[i:i + 32]
            xb = torch.from_numpy(np.stack([augment(xtr[j], labels[ytr[j]]) for j in b]))
            loss = loss_fn(model(xb), torch.from_numpy(ytr[b]))
            opt.zero_grad(); loss.backward(); opt.step()
        _, acc = evaluate(model, x[va], y[va])
        if acc > best:
            best = acc
            torch.save({"state": model.state_dict(), "labels": labels, "val_signers": val_signers}, out)
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep:3d} loss {loss.item():.3f} val acc {acc:.3f} (best {best:.3f})")
    model.load_state_dict(torch.load(out)["state"])
    pred, acc = evaluate(model, x[va], y[va])
    text = f"best val acc {acc:.3f}\n" + report(pred, y[va], labels)
    print(text)
    return acc, text


def make_synthetic(d: Path, n_signers=10, per=6):
    """단어마다 다른 손 궤적 + 촬영자마다 다른 체형/노이즈"""
    for w in VOCAB[:6]:
        (d / w).mkdir(parents=True)
        base = np.random.RandomState(abs(hash(w)) % 2**31).normal(0, 0.5, (SEQ_LEN, N_POINTS * 2))
        for s in range(n_signers):
            for k in range(per):
                x = base * np.random.uniform(0.85, 1.15) + np.random.normal(0, 0.15, base.shape)
                np.save(d / w / f"NIA_SL_WORD0001_REAL{s:02d}_F_{k}.npy", x.astype(np.float32))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=80)
    a = ap.parse_args()
    if a.synthetic:
        with tempfile.TemporaryDirectory() as tmp:
            make_synthetic(Path(tmp) / "npy")
            acc, _ = train(Path(tmp) / "npy", Path(tmp) / "m.pt", epochs=15)
        assert acc > 0.9, acc
        print("train self-check OK")
    else:
        acc, text = train(DATA, MODEL_PATH, a.epochs)
        (MODEL_PATH.parent / "report.txt").write_text(text, encoding="utf-8")
        print(f"저장: {MODEL_PATH}  (목표 val 0.80, 현재 {acc:.2f})")
