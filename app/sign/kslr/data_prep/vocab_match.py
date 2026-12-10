"""Phase 1: AI Hub 단어 라벨(morpheme zip)에서 우리 어휘 14개를 찾는다.

실행: python sign/data_prep/vocab_match.py
출력: sign/data_prep/word_index.json  (단어 -> [{word_id, signer, split, angles}])
"""
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AIHUB = ROOT / "data" / "aihub" / "004.수어영상"
ZIPS = {
    "train": AIHUB / "1.Training/라벨링데이터/REAL/WORD/01_real_word_morpheme.zip",
    "val": AIHUB / "2.Validation/라벨링데이터/REAL/WORD/01_real_word_morpheme.zip",
}
VOCAB = ["머리", "배", "목", "허리", "아프다", "오늘", "어제", "일주일",
         "열", "기침", "콧물", "네", "아니요", "감사합니다"]
NAME_RE = re.compile(r"NIA_SL_(WORD\d+)_REAL(\d+)_([A-Z])_morpheme\.json$")


def load_labels():
    """(word_id, signer, split) -> {"name": 라벨, "angles": set}"""
    clips = {}
    for split, path in ZIPS.items():
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                m = NAME_RE.search(info.filename)
                if not m:
                    continue
                word_id, signer, angle = m.groups()
                key = (word_id, signer, split)
                if key not in clips:
                    data = json.loads(z.read(info))["data"]
                    names = [a["name"] for d in data for a in d["attributes"]]
                    clips[key] = {"name": " ".join(names), "angles": set()}
                clips[key]["angles"].add(angle)
    return clips


def main():
    clips = load_labels()
    by_name = defaultdict(list)
    for (word_id, signer, split), c in clips.items():
        by_name[c["name"]].append({"word_id": word_id, "signer": signer, "split": split,
                                   "angles": sorted(c["angles"])})
    names = sorted(by_name)
    print(f"전체 클립(촬영자x단어) {len(clips)}개, 라벨 종류 {len(names)}개\n")
    print("| 단어 | 있음 | 클립 수(train/val) | 촬영자 수 | word_id | 비슷한 라벨 |")
    print("|---|---|---|---|---|---|")
    index = {}
    for w in VOCAB:
        hits = by_name.get(w, [])
        similar = [n for n in names if w in n and n != w][:6]
        tr = sum(h["split"] == "train" for h in hits)
        ids = sorted({h["word_id"] for h in hits})
        print(f"| {w} | {'O' if hits else 'X'} | {tr}/{len(hits) - tr} | "
              f"{len({h['signer'] for h in hits})} | {','.join(ids)} | {', '.join(similar)} |")
        index[w] = hits
    out = Path(__file__).with_name("word_index.json")
    out.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
