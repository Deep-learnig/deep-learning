"""Phase 2: AI Hub 영상 zip을 디스크에 저장하지 않고 스트리밍으로 받아서, 필요한 영상만 MediaPipe 키포인트로 바꾼다.

- AI Hub는 해외 IP(Colab 등) 다운로드를 막아서 국내 PC에서 실행해야 한다.
- 다운로드 -> tar 해제 -> zip 해제가 전부 메모리 스트림이라 디스크 여유 공간이 거의 필요 없다.
- zip 구성(probe 결과): 단어 "NN-1" = 촬영자 NN의 WORD0001~1500, "NN" = WORD1501~3000. 문장도 촬영자별.

실행 (API 키는 환경변수로, 코드/명령에 직접 쓰지 않음):
    $env:AIHUB_APIKEY = "..."
    .venv-sign\\Scripts\\python.exe sign/data_prep/stream_extract.py --auto      # 필요한 zip을 골라 전부 처리 (재실행하면 이어서)
    .venv-sign\\Scripts\\python.exe sign/data_prep/stream_extract.py --probe     # zip별 첫 영상 이름만 확인
    .venv-sign\\Scripts\\python.exe sign/data_prep/stream_extract.py 39547 ...   # 특정 zip
    .venv-sign\\Scripts\\python.exe sign/data_prep/stream_extract.py --selftest
출력: data/npy/{단어}/{영상}_{시작초}.npy  (30, 98), data/npy/done.json, data/npy/probe.json
"""
import io
import json
import os
import re
import struct
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, KSLR, load_env  # noqa: E402

OUT = DATA_DIR / "npy"
URL = "https://api.aihub.or.kr/down/0.6/103.do?fileSn={}"
PART_RE = re.compile(r"(.+)\.part(\d+)$")
ID_RE = re.compile(r"(WORD|SEN)(\d+)_REAL(\d+)")
WORD_KEYS = [str(k) for k in range(39546, 39578)]                                    # 단어 영상 01~32
SEN_KEYS = [str(k) for k in list(range(39625, 39634)) + list(range(39523, 39546))]  # 문장 영상 01~32
JOBS = int(os.environ.get("SIGN_JOBS", "2"))  # 동시 다운로드 수. 1개 7MB/s, 4개 합쳐도 8MB/s (회선/서버 한도)
LOCK = threading.Lock()


class ResumableStream(io.RawIOBase):
    """연결이 끊기면 Range 헤더로 끊긴 위치부터 다시 받는 읽기 스트림"""

    def __init__(self, opener, tries=20):
        self.opener, self.tries, self.pos = opener, tries, 0
        self.resp = opener(0)

    def readable(self):
        return True

    def readinto(self, b):
        for i in range(self.tries):
            try:
                n = self.resp.readinto(b)
                self.pos += n
                return n
            except Exception as e:  # noqa: BLE001 - IncompleteRead, timeout, 연결 끊김
                print(f"  연결 끊김 ({e}), {self.pos / 2**30:.2f}GB 지점부터 다시 ({i + 1}/{self.tries})", flush=True)
                time.sleep(min(60, 5 * (i + 1)))
                try:
                    self.resp = self.opener(self.pos)
                except NoRange:
                    raise
                except Exception as e2:  # noqa: BLE001
                    print(f"  다시 연결 실패: {e2}", flush=True)
        raise RuntimeError(f"{self.tries}번 다시 연결했지만 실패")


class NoRange(RuntimeError):
    pass


def http_range(filekey, start, end, tries=6):
    """[start, end] 바이트만 받는다. (데이터, Content-Range 헤더)"""
    key = os.environ.get("AIHUB_APIKEY") or sys.exit("AIHUB_APIKEY 환경변수가 없어요")
    req = urllib.request.Request(URL.format(filekey), headers={"apikey": key, "Range": f"bytes={start}-{end}"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:  # 전체 파일을 주려는 것 -> 읽지 말고 바로 닫음
                    raise NoRange(f"서버가 Range를 지원하지 않음 (HTTP {resp.status})")
                data = resp.read()
                if len(data) != end - start + 1:
                    raise IOError(f"{len(data)}바이트만 옴 (기대 {end - start + 1})")
                return data, resp.headers.get("Content-Range", "")
        except NoRange:
            raise
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')}") from None
        except Exception as e:  # noqa: BLE001 - 끊김, timeout
            print(f"  [{filekey}] range 실패 ({e}), 다시 {i + 1}/{tries}", flush=True)
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"{start}-{end} 구간을 {tries}번 시도했지만 실패")


class SeekFile(io.RawIOBase):
    """읽기 전용 seek 가능 파일의 공통 부분. readinto는 가능한 만큼 꽉 채운다 (zipfile/tarfile이 짧은 읽기를 싫어함)"""
    size = pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = [off, self.pos + off, self.size + off][whence]
        return self.pos

    def readinto(self, b):
        n = 0
        while n < len(b) and self.pos < self.size:
            chunk = self.read_at(self.pos, len(b) - n)
            b[n:n + len(chunk)] = chunk
            n += len(chunk)
            self.pos += len(chunk)
        return n


class RangeFile(SeekFile):
    """HTTP Range로 필요한 곳만 받는 원격 파일. 블록 단위 캐시"""

    def __init__(self, fetch, size, block=1 << 20):
        self.fetch, self.size, self.block, self.cache = fetch, size, block, {}

    def read_at(self, pos, n):
        bi = pos // self.block
        if bi not in self.cache:
            if len(self.cache) >= 32:
                self.cache.pop(next(iter(self.cache)))
            self.cache[bi] = self.fetch(bi * self.block, min(self.size, (bi + 1) * self.block) - 1)
        o = pos - bi * self.block
        return self.cache[bi][o:o + n]


class PartsView(SeekFile):
    """tar 안에 흩어진 zip.part{오프셋} 들을 하나의 zip 파일처럼 보이게 한다"""

    def __init__(self, f, parts):  # parts: [(zip 오프셋, tar 안 데이터 위치, 크기)] 정렬됨
        for (a, _, n), (b, _, _) in zip(parts, parts[1:]):
            if a + n != b:
                raise RuntimeError(f"part가 이어지지 않음: {a}+{n} != {b}")
        self.f, self.parts, self.size = f, parts, parts[-1][0] + parts[-1][2]

    def read_at(self, pos, n):
        for start, data_off, size in self.parts:
            if start <= pos < start + size:
                self.f.seek(data_off + pos - start)
                return self.f.read(min(n, start + size - pos))
        return b""


def open_remote_zip(fetch, size, block=1 << 20):
    """tar(zip.part들) 원격 파일 -> zipfile.ZipFile. 실제로 받는 건 tar 헤더 + zip 목차 정도"""
    rf = RangeFile(fetch, size, block)
    with tarfile.open(fileobj=rf, mode="r:") as tar:
        parts = sorted((int(m.group(2)), t.offset_data, t.size) for t in tar.getmembers()
                       if t.isfile() and (m := PART_RE.match(t.name)))
    return zipfile.ZipFile(PartsView(rf, parts)), rf


def zip_chunks_from_tar(fileobj):
    """tar 스트림 안의 xxx.zip.part{바이트 오프셋} 들을 순서대로 이어 붙인 바이트 스트림.
    AI Hub part 이름의 숫자는 순번이 아니라 시작 바이트 위치 (part0, part1073741824, ...)"""
    expected, prefix = 0, None
    with tarfile.open(fileobj=fileobj, mode="r|") as tar:
        for m in tar:
            if not m.isfile():
                continue
            mt = PART_RE.match(m.name)
            if not mt:
                raise RuntimeError(f"예상 못 한 파일: {m.name}")
            if prefix is None:
                prefix = mt.group(1)
            if mt.group(1) != prefix or int(mt.group(2)) != expected:
                # ponytail: part 순서가 섞여 오면 스트리밍 불가 -> 그때는 디스크에 받아서 병합
                raise RuntimeError(f"part 순서 다름: {m.name} (기대 part{expected})")
            expected += m.size
            f = tar.extractfile(m)
            while chunk := f.read(1 << 20):
                yield chunk


def iter_stored_zip(chunks):
    """무압축(stored) zip 스트림 -> (이름, 내용). 로컬 헤더에 크기가 0이고 뒤에 data descriptor가
    오는 형식(AI Hub)도 처리: PK\\x07\\x08 뒤의 크기 값이 실제 길이와 맞는 위치를 찾는다."""
    buf, it = bytearray(), iter(chunks)

    def need(n):
        while len(buf) < n:
            c = next(it, None)
            if c is None:
                return False
            buf.extend(c)
        return True

    while need(30) and buf[:4] == b"PK\x03\x04":
        flags, method = struct.unpack("<HH", buf[6:10])
        csize = struct.unpack("<I", buf[18:22])[0]
        nlen, elen = struct.unpack("<HH", buf[26:30])
        need(30 + nlen + elen)
        name = bytes(buf[30:30 + nlen]).decode("utf-8", "replace")
        extra = bytes(buf[30 + nlen:30 + nlen + elen])
        if method != 0:
            raise RuntimeError(f"압축된 항목은 지원 안 함: {name} (method {method})")
        if csize == 0xFFFFFFFF:  # zip64 extra: id 0x0001 -> usize(8), csize(8)
            i = 0
            while i + 4 <= len(extra):
                hid, hlen = struct.unpack("<HH", extra[i:i + 4])
                if hid == 1:
                    csize = struct.unpack("<Q", extra[i + 12:i + 20])[0]
                i += 4 + hlen
        del buf[:30 + nlen + elen]
        if not flags & 8 or csize:  # 크기를 알고 있음
            need(csize)
            data = bytes(buf[:csize])
            del buf[:csize]
            if flags & 8:  # descriptor 건너뛰기 (서명 있을 수도 없을 수도)
                need(24)
                skip = 4 if buf[:4] == b"PK\x07\x08" else 0
                skip += 20 if buf[skip + 12:skip + 16] != b"PK\x03\x04" and buf[skip + 12:skip + 16] != b"PK\x01\x02" else 12
                del buf[:skip]
            yield name, data
            continue
        pos = 0
        while True:  # descriptor 찾기
            j = buf.find(b"PK\x07\x08", pos)
            if j < 0:
                pos = max(0, len(buf) - 3)
                if not need(len(buf) + 1):
                    raise RuntimeError(f"zip이 중간에 끊김: {name}")
                continue
            if not need(j + 24):
                raise RuntimeError(f"zip이 중간에 끊김: {name}")
            if struct.unpack("<I", buf[j + 8:j + 12])[0] == j:
                dlen = 16
            elif struct.unpack("<Q", buf[j + 8:j + 16])[0] == j:
                dlen = 24
            else:
                pos = j + 1
                continue
            data = bytes(buf[:j])
            del buf[:j + dlen]
            yield name, data
            break


def open_stream(filekey, pos=0):
    key = os.environ.get("AIHUB_APIKEY") or sys.exit("AIHUB_APIKEY 환경변수가 없어요")
    headers = {"apikey": key}
    if pos:
        headers["Range"] = f"bytes={pos}-"
    try:
        resp = urllib.request.urlopen(urllib.request.Request(URL.format(filekey), headers=headers), timeout=120)
        if pos and resp.status != 206:
            resp.close()
            raise NoRange("서버가 이어받기(Range)를 지원하지 않음")
        return resp
    except urllib.error.HTTPError as e:  # AI Hub는 인증 실패, 해외 IP 등을 502 + 메시지로 준다
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')}") from None


def load_json(p, default):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def save_done(filekey, info):
    with LOCK:
        done_file = OUT / "done.json"
        done = load_json(done_file, {})
        done[filekey] = info
        done_file.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")


def save_clips(filekey, vid, data, by_video, info, tmp):
    from features import video_to_seq
    import numpy as np

    for t in by_video.get(vid, []):
        tmp.write_bytes(data)
        seq = video_to_seq(tmp, t["start"], t["end"])
        if seq is None:
            info["skipped"] += 1
            continue
        d = OUT / t["word"]
        d.mkdir(exist_ok=True)
        np.save(d / f"{vid[:-4]}_{t['start']:.2f}.npy", seq)
        info["saved"] += 1
        print(f"[{filekey}] {t['word']} <- {vid}", flush=True)


def run_fast(filekey: str, by_video: dict):
    """zip 전체를 받지 않고, 목차를 읽어 필요한 mp4만 Range로 받는다"""
    if filekey in load_json(OUT / "done.json", {}):
        print(filekey, "이미 처리함"); return
    t0 = time.time()
    _, cr = http_range(filekey, 0, 511)
    if not re.fullmatch(r"bytes 0-511/\d+", cr.strip()):
        raise NoRange(f"전체 크기를 알 수 없음 (Content-Range: {cr!r})")
    size = int(cr.rsplit("/", 1)[1])
    zf, rf = open_remote_zip(lambda a, b: http_range(filekey, a, b)[0], size)
    infos = [i for i in zf.infolist() if i.filename.endswith(".mp4")]
    info = {"mp4": len(infos), "saved": 0, "skipped": 0, "first": Path(infos[0].filename).name,
            "last": Path(infos[-1].filename).name, "mode": "range"}
    tmp = OUT / f"_tmp_{filekey}.mp4"
    for zi in infos:
        vid = Path(zi.filename).name
        if vid in by_video:
            save_clips(filekey, vid, zf.read(zi), by_video, info, tmp)
    tmp.unlink(missing_ok=True)
    info["minutes"] = round((time.time() - t0) / 60, 1)
    save_done(filekey, info)
    print(f"[{filekey}] 완료: {info}", flush=True)


def run(filekey: str, by_video: dict, expected=None):
    """expected: 이 zip에 있을 목표 영상 이름들. 다 찾으면 나머지는 받지 않고 끝낸다 (zip 안은 번호 순)"""
    if filekey in load_json(OUT / "done.json", {}):
        print(filekey, "이미 처리함"); return
    info = {"mp4": 0, "saved": 0, "skipped": 0, "first": None, "last": None}
    tmp = OUT / f"_tmp_{filekey}.mp4"
    t0 = time.time()
    resp = ResumableStream(lambda pos: open_stream(filekey, pos))
    for name, data in iter_stored_zip(zip_chunks_from_tar(io.BufferedReader(resp, 1 << 20))):
        vid = Path(name).name
        if not vid.endswith(".mp4"):
            continue
        info["mp4"] += 1
        info["first"] = info["first"] or vid
        info["last"] = vid
        save_clips(filekey, vid, data, by_video, info, tmp)
        if expected:
            expected.discard(vid)
            if not expected:
                info["early_stop"] = True
                print(f"[{filekey}] 필요한 영상 다 찾음 -> 나머지 건너뜀", flush=True)
                break
        if info["mp4"] % 2000 == 0:
            print(f"[{filekey}] mp4 {info['mp4']}개 지남 ({vid}, {(time.time() - t0) / 60:.0f}분)", flush=True)
    tmp.unlink(missing_ok=True)
    info["minutes"] = round((time.time() - t0) / 60)
    save_done(filekey, info)
    print(f"[{filekey}] 완료: {info}", flush=True)


USE_RANGE = [True]


def run_with_retry(filekey, by_video, tries=3, expected=()):
    for i in range(tries):
        try:
            if USE_RANGE[0]:
                try:
                    return run_fast(filekey, by_video)
                except NoRange as e:
                    print(f"{e} -> 전체 스트리밍 방식으로 전환", flush=True)
                    USE_RANGE[0] = False
            return run(filekey, by_video, set(expected))
        except Exception as e:  # noqa: BLE001 - 네트워크 끊김 등은 zip 처음부터 다시
            print(f"[{filekey}] 실패 {i + 1}/{tries}: {e}", flush=True)
            time.sleep(30)


def probe(filekeys):
    """각 zip의 앞부분만 받아서 처음 영상 이름을 본다 (몇 MB만 받음)"""
    result = load_json(OUT / "probe.json", {})
    for k in filekeys:
        if k in result and not result[k][0].startswith("에러"):
            continue
        try:
            resp = open_stream(k)
            names = []
            for n, _ in iter_stored_zip(zip_chunks_from_tar(resp)):
                if n.endswith(".mp4"):
                    names.append(Path(n).name)
                    break
            resp.close()
        except Exception as e:  # noqa: BLE001 - 하나 실패해도 나머지는 계속
            names = [f"에러: {e}"]
        result[k] = names
        print(k, names, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def zip_ranges(probe_result):
    """zip -> (종류, 촬영자, 시작 번호, 다음 zip 시작 번호)"""
    starts = []
    for k, names in probe_result.items():
        m = ID_RE.search(names[0]) if names else None
        if m:
            starts.append((m.group(1), m.group(3), int(m.group(2)), k))
    return {k: (kind, sg, st, min([s for kd, g, s, _ in starts if kd == kind and g == sg and s > st], default=10**9))
            for kind, sg, st, k in starts}


def expected_videos(rng, targets):
    kind, signer, start, nxt = rng
    return {t["video"] for t in targets if (m := ID_RE.search(t["video"])) and m.group(1) == kind
            and m.group(3) == signer and start <= int(m.group(2)) < nxt}


def cheap_first(keys, rngs, targets):
    """싼 zip부터: zip 앞쪽에서 끝나는 문장 zip -> 거의 끝까지 받아야 하는 zip -> 단어 zip(머리/목/콧물/아프다, 92%까지 받아야 함).
    같은 묶음 안에서는 촬영자 순서라, 중간에 학습해도 여러 사람 데이터가 섞여 있다."""
    def key(k):
        kind, signer, start, nxt = rngs[k]
        nums = [int(ID_RE.search(v).group(2)) for v in expected_videos(rngs[k], targets)]
        frac = (max(nums) - start + 1) / (min(nxt, start + 1000) - start)
        return kind == "WORD", frac > 0.6, signer, frac
    order = sorted(keys, key=key)
    # 문장 zip 4개(촬영자 2명)마다 단어 zip 1개를 끼워서, 시간이 모자라도 머리/목/콧물이 몇 명분은 들어가게
    sen = [k for k in order if rngs[k][0] == "SEN"]
    word = [k for k in order if rngs[k][0] == "WORD"]
    if os.environ.get("SIGN_WORDS_FIRST") == "1":  # 문장 단어가 이미 충분할 때: 머리/목/콧물부터
        return word + sen
    out = []
    while sen or word:
        out += sen[:4] + word[:1]
        sen, word = sen[4:], word[1:]
    return out


def needed_zips(probe_result, targets):
    """zip마다 (종류, 촬영자, 시작 번호)로 구간을 만들고, 목표 영상이 들어 있는 zip만 고른다"""
    starts = []
    for k, names in probe_result.items():
        m = ID_RE.search(names[0]) if names else None
        if m:
            starts.append((m.group(1), m.group(3), int(m.group(2)), k))
    starts.sort()
    need = []
    for kind, signer, start, k in starts:
        nxt = min([s for kd, sg, s, _ in starts if kd == kind and sg == signer and s > start], default=10**9)
        if any((m := ID_RE.search(t["video"])) and m.group(1) == kind and m.group(3) == signer
               and start <= int(m.group(2)) < nxt for t in targets):
            need.append((signer, kind, k))
    return [k for *_, k in sorted(need)]  # 촬영자 순서대로: 중간에 멈춰도 사람 단위로 고르게 쌓임


def selftest():
    """AI Hub 형식(무압축 + data descriptor, 크기 0) zip -> part 분할 -> tar 스트림을 거꾸로 풀어 원본과 비교"""
    class NoSeek(io.RawIOBase):  # 이렇게 쓰면 zipfile이 크기 0 + data descriptor로 기록한다
        def __init__(self):
            self.b = bytearray()
        def writable(self):
            return True
        def write(self, d):
            self.b.extend(d); return len(d)
    files = {"a/NIA_SL_WORD0001_REAL01_F.mp4": os.urandom(300_000) + b"PK\x07\x08" + os.urandom(50),
             "a/NIA_SL_WORD0002_REAL01_F.mp4": b"x" * 200_000, "a/b.txt": b"hi"}
    raw = NoSeek()
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_STORED) as z:
        for n, d in files.items():
            z.writestr(n, d)
    raw = bytes(raw.b)
    assert raw[6] & 8 and raw[18:22] == b"\0\0\0\0", "테스트 zip이 descriptor 형식이 아님"
    tbuf = io.BytesIO()
    with tarfile.open(fileobj=tbuf, mode="w") as tar:
        for i in range(0, len(raw), 100_000):
            ti = tarfile.TarInfo(f"004/x.zip.part{i}")  # AI Hub처럼 바이트 오프셋
            ti.size = len(raw[i:i + 100_000])
            tar.addfile(ti, io.BytesIO(raw[i:i + 100_000]))
    tbuf.seek(0)
    assert dict(iter_stored_zip(zip_chunks_from_tar(tbuf))) == files
    # 연결이 중간에 두 번 끊겨도 이어받기로 같은 결과
    tar_bytes, cuts = tbuf.getvalue(), [150_000, 400_000]

    class Flaky(io.BytesIO):
        def readinto(self, b):
            if cuts and self.tell() + len(b) > cuts[0] - self.start:
                cuts.pop(0)
                raise ConnectionResetError("가짜 끊김")
            return super().readinto(b)

    def opener(pos):
        f = Flaky(tar_bytes[pos:]); f.start = pos
        return f
    global time
    real_sleep, time.sleep = time.sleep, lambda s: None
    try:
        rs = ResumableStream(opener)
        assert dict(iter_stored_zip(zip_chunks_from_tar(io.BufferedReader(rs, 65536)))) == files
    finally:
        time.sleep = real_sleep
    assert not cuts, "끊김 테스트가 실행되지 않음"
    # Range 방식: 긴 한글 경로 tar(pax 헤더) 안의 part들에서 필요한 파일만 읽기
    tbuf2 = io.BytesIO()
    with tarfile.open(fileobj=tbuf2, mode="w") as tar:
        for i in range(0, len(raw), 100_000):
            ti = tarfile.TarInfo(f"004.수어영상/1.Training/원천데이터/REAL/SEN/01_real_sen_video.zip.part{i}")
            ti.size = len(raw[i:i + 100_000])
            tar.addfile(ti, io.BytesIO(raw[i:i + 100_000]))
    tb, got = tbuf2.getvalue(), []

    def fetch(a, b):
        got.append(b - a + 1)
        return tb[a:b + 1]
    zf, _ = open_remote_zip(fetch, len(tb), block=4096)
    want = "a/NIA_SL_WORD0002_REAL01_F.mp4"
    assert zf.read(want) == files[want]
    assert sum(got) < len(tb) * 0.6, f"너무 많이 받음: {sum(got)} / {len(tb)}"
    # 크기를 아는 일반 zip도
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_STORED) as z:
        for n, d in files.items():
            z.writestr(n, d)
    assert dict(iter_stored_zip([zbuf.getvalue()])) == files
    targets = [{"video": "NIA_SL_WORD1152_REAL03_F.mp4"}, {"video": "NIA_SL_SEN0100_REAL01_F.mp4"}]
    pr = {"a": ["NIA_SL_WORD1501_REAL03_D.mp4"], "b": ["NIA_SL_WORD0001_REAL03_D.mp4"],
          "c": ["NIA_SL_SEN0001_REAL01_D.mp4"], "d": ["NIA_SL_SEN1001_REAL01_D.mp4"]}
    assert needed_zips(pr, targets) == ["c", "b"], needed_zips(pr, targets)
    assert expected_videos(zip_ranges(pr)["b"], targets) == {"NIA_SL_WORD1152_REAL03_F.mp4"}
    assert expected_videos(zip_ranges(pr)["a"], targets) == set()
    assert cheap_first(["b", "c"], zip_ranges(pr), targets) == ["c", "b"]
    print("stream_extract self-check OK")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--selftest"]:
        selftest()
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    load_env()
    targets = json.loads((KSLR / "data_prep/targets.json").read_text(encoding="utf-8"))
    by_video = {}
    for t in targets:
        by_video.setdefault(t["video"], []).append(t)
    if args == ["--probe"]:
        probe(WORD_KEYS + SEN_KEYS)
    elif args == ["--auto"]:
        keys = needed_zips(probe(WORD_KEYS + SEN_KEYS), targets)
        done = load_json(OUT / "done.json", {})
        rngs = zip_ranges(load_json(OUT / "probe.json", {}))
        todo = cheap_first([k for k in keys if k not in done], rngs, targets)
        print(f"필요한 zip {len(keys)}개, 남은 것 {len(todo)}개 (싼 것부터): {todo}", flush=True)
        with ThreadPoolExecutor(JOBS) as ex:
            list(ex.map(lambda k: run_with_retry(k, by_video, expected=expected_videos(rngs[k], targets)), todo))
        print("전부 끝:", load_json(OUT / "done.json", {}))
    else:
        for k in args:
            run_with_retry(k, by_video)
