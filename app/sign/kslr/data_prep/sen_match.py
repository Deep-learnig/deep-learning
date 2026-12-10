"""Phase 1 보충: 문장 라벨(sen morpheme zip)에서 단어 구간(start/end)을 찾는다.

실행: python sign/data_prep/sen_match.py
출력: sign/data_prep/sen_index.json  (단어 -> [{file, signer, split, start, end}])
"""
import json
import re
import zipfile
from collections import Counter, defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, KSLR  # noqa: E402

AIHUB = DATA_DIR / "aihub" / "004.수어영상"
# 단어 정확 일치 + 대체 후보
TARGETS = ["머리", "배", "목", "허리", "아프다", "오늘", "어제", "일주일", "열", "기침",
           "콧물", "네", "아니요", "감사합니다", "감사", "맞다", "아니다", "없다", "예",
           "고맙다", "주", "칠일", "어저께", "감기", "열나다", "발열"]
NAME_RE = re.compile(r"NIA_SL_(SEN\d+)_REAL(\d+)_([A-Z])_morpheme\.json$")


def main():
    hits = defaultdict(list)
    names = Counter()
    for path in sorted(AIHUB.rglob("*sen_morpheme.zip")):
        split = "val" if "Validation" in str(path) else "train"
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                m = NAME_RE.search(info.filename)
                if not m or m.group(3) != "F":  # 각도별 라벨은 같으니 정면만 읽음
                    continue
                for d in json.loads(z.read(info))["data"]:
                    for a in d["attributes"]:
                        n = a["name"].strip()
                        names[n] += 1
                        if n in TARGETS:
                            hits[n].append({"file": f"NIA_SL_{m.group(1)}_REAL{m.group(2)}",
                                            "signer": m.group(2), "split": split,
                                            "start": d["start"], "end": d["end"]})
    print(f"문장 라벨 단어 종류 {len(names)}개\n")
    print("| 단어 | 구간 수(train/val) | 촬영자 수 |")
    print("|---|---|---|")
    for t in TARGETS:
        h = hits.get(t, [])
        tr = sum(x["split"] == "train" for x in h)
        print(f"| {t} | {tr}/{len(h) - tr} | {len({x['signer'] for x in h})} |")
    near = {t: [n for n in names if t in n and n != t][:8] for t in TARGETS if len(t) > 1}
    print("\n비슷한 라벨:", json.dumps({k: v for k, v in near.items() if v}, ensure_ascii=False))
    out = Path(__file__).with_name("sen_index.json")
    out.write_text(json.dumps(hits, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
