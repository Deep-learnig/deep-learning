"""AI Hub 키포인트 zip 앞부분만 받아 형식 확인: 파일 이름 순서, JSON 구조. 키는 .env 의 AIHUB_APIKEY"""
import json, os, sys, zlib, struct
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[2]
for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"'))
from stream_extract import open_stream, zip_chunks_from_tar
from kp_zip import iter_zip

key = sys.argv[1] if len(sys.argv) > 1 else "39600"
names, shown, n = [], False, 0
for name, data in iter_zip(zip_chunks_from_tar(open_stream(key))):
    n += 1
    if n <= 5 or n % 5000 == 0:
        print(n, name, len(data), flush=True)
    if not shown and name.endswith(".json"):
        print(data[:1500].decode("utf-8", "replace")); shown = True
    if n >= 20000:
        break
