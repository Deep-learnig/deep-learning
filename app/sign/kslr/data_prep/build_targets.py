"""Phase 2 준비: AI Hub 라벨에서 우리 단어 구간 목록(정면 F 각도)을 만든다. Colab 추출이 이 파일을 읽는다.

실행: python sign/data_prep/build_targets.py
출력: sign/data_prep/targets.json  [{word, aihub_label, video, signer, split, start, end}]
"""
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import AIHUB_ALIAS, DATA_DIR, MAX_CLIPS_PER_WORD  # noqa: E402

AIHUB = DATA_DIR / "aihub" / "004.수어영상"
NAME_RE = re.compile(r"NIA_SL_((?:WORD|SEN)\d+_REAL(\d+))_F_morpheme\.json$")
LABEL_TO_WORD = {lab: w for w, labs in AIHUB_ALIAS.items() for lab in labs}


def main():
    found = defaultdict(list)
    for path in sorted(AIHUB.rglob("*morpheme.zip")):
        split = "val" if "Validation" in str(path) else "train"
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                m = NAME_RE.search(info.filename)
                if not m:
                    continue
                # ponytail: 문장 1100번 이후는 zip 끝쪽이라 그것 때문에 zip 전체를 받게 됨 -> 제외. 데이터가 모자라면 풀 것
                if m.group(1).startswith("SEN") and int(m.group(1)[3:7]) > 1100:
                    continue
                if m.group(1).startswith("WORD2573"):  # 체온 두 번째 버전. WORD0288(16명)로 충분, 이건 zip 끝쪽
                    continue
                for d in json.loads(z.read(info))["data"]:
                    for a in d["attributes"]:
                        word = LABEL_TO_WORD.get(a["name"].strip())
                        if word:
                            found[word].append({
                                "word": word, "aihub_label": a["name"].strip(),
                                "video": f"NIA_SL_{m.group(1)}_F.mp4", "signer": m.group(2),
                                "split": split, "start": d["start"], "end": d["end"]})
    targets = []
    for word, items in found.items():
        # 촬영자를 번갈아 가며 골라서 상한을 넘겨도 사람이 고르게 남게
        by_signer = defaultdict(list)
        for it in items:
            by_signer[it["signer"]].append(it)
        picked, queues = [], list(by_signer.values())
        while len(picked) < MAX_CLIPS_PER_WORD and any(queues):
            for q in queues:
                if q and len(picked) < MAX_CLIPS_PER_WORD:
                    picked.append(q.pop(0))
        targets += picked
        print(f"{word}: {len(picked)}개 (전체 {len(items)}, 촬영자 {len(by_signer)}명)")
    out = Path(__file__).with_name("targets.json")
    out.write_text(json.dumps(targets, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"총 {len(targets)}개 구간, 영상 {len({t['video'] for t in targets})}개 -> {out}")


if __name__ == "__main__":
    main()
