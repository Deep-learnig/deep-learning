"""Phase 2 보충: 팀원 촬영 영상 data/custom/단어_촬영자_번호.mp4 -> data/npy/{단어}/custom_{촬영자}_{번호}.npy

실행: python sign/data_prep/extract_custom.py
영상 전체를 한 단어로 본다 (앞뒤 손 내린 구간은 손이 안 잡혀서 0으로 들어감).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import VOCAB  # noqa: E402
from features import video_to_seq  # noqa: E402

from config import DATA_DIR  # noqa: E402

SRC = DATA_DIR / "custom"
OUT = DATA_DIR / "npy"


def main():
    ok = skip = 0
    for p in sorted(SRC.glob("*.mp4")):
        parts = p.stem.split("_")
        if len(parts) != 3 or parts[0] not in VOCAB:
            print("이름 형식 아님 (단어_촬영자_번호.mp4, 단어는 config.VOCAB):", p.name)
            continue
        word, who, num = parts
        out = OUT / word / f"custom_{who}_{num}.npy"
        if out.exists():
            continue
        seq = video_to_seq(p)
        if seq is None:
            print("손이 거의 안 보여서 제외:", p.name)
            skip += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, seq)
        ok += 1
    print(f"저장 {ok}, 제외 {skip}")


if __name__ == "__main__":
    main()
