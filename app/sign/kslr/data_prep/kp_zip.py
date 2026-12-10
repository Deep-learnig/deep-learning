"""무압축/deflate zip 스트림 -> (이름, 내용). data descriptor(크기 0) 형식도 처리.
want(name)이 False인 항목은 내용 대신 None (크기를 알면 압축 해제도 안 함)."""
import struct
import zlib


def iter_zip(chunks, want=lambda n: True):
    it, buf, p = iter(chunks), bytearray(), 0

    def need(n):
        nonlocal buf, p
        if p > 1 << 22:
            del buf[:p]
            p = 0
        while len(buf) - p < n:
            c = next(it, None)
            if c is None:
                return False
            buf += c
        return True

    while need(30) and buf[p:p + 4] == b"PK\x03\x04":
        flags, method = struct.unpack_from("<HH", buf, p + 6)
        csize = struct.unpack_from("<I", buf, p + 18)[0]
        nlen, elen = struct.unpack_from("<HH", buf, p + 26)
        need(30 + nlen + elen)
        name = bytes(buf[p + 30:p + 30 + nlen]).decode("utf-8", "replace")
        extra = bytes(buf[p + 30 + nlen:p + 30 + nlen + elen])
        if csize == 0xFFFFFFFF:
            i = 0
            while i + 4 <= len(extra):
                hid, hlen = struct.unpack_from("<HH", extra, i)
                if hid == 1:
                    csize = struct.unpack_from("<Q", extra, i + 12)[0]
                i += 4 + hlen
        p += 30 + nlen + elen
        wanted = want(name)
        if csize or not flags & 8:  # 크기를 앎
            need(csize)
            raw = bytes(buf[p:p + csize]) if wanted else None
            p += csize
            data = (zlib.decompress(raw, -15) if method == 8 else raw) if wanted else None
        elif method == 8:  # 끝을 알려면 압축을 풀어 봐야 함
            d, out = zlib.decompressobj(-15), []
            while not d.eof:
                if len(buf) - p == 0 and not need(1):
                    raise RuntimeError(f"zip이 중간에 끊김: {name}")
                piece = bytes(buf[p:p + 65536])
                out.append(d.decompress(piece))
                p += len(piece) - len(d.unused_data)
            data = b"".join(out) if wanted else None
        else:
            raise RuntimeError(f"크기 없는 무압축 항목: {name} (stream_extract.iter_stored_zip 사용)")
        if flags & 8:  # data descriptor: [서명] crc csize usize (4 또는 8바이트)
            need(28)
            s = 4 if buf[p:p + 4] == b"PK\x07\x08" else 0
            p += s + (12 if buf[p + s + 12:p + s + 14] == b"PK" else 20)
        yield name, data


if __name__ == "__main__":
    import io
    import zipfile

    class NoSeek(io.RawIOBase):
        def __init__(self): self.b = bytearray()
        def writable(self): return True
        def write(self, d): self.b.extend(d); return len(d)
    files = {f"k/NIA_SL_WORD{i:04d}_REAL01_F_{j:012d}_keypoints.json": (b'{"people":{"x":[%d]}}' % (i * j)) * 50
             for i in range(1, 4) for j in range(3)}
    for seekable in (False, True):
        raw = NoSeek() if not seekable else io.BytesIO()
        with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as z:
            for n, d in files.items():
                z.writestr(n, d)
        b = bytes(raw.b) if not seekable else raw.getvalue()
        chunks = [b[i:i + 777] for i in range(0, len(b), 777)]
        assert dict(iter_zip(chunks)) == files
        got = dict(iter_zip(chunks, want=lambda n: "WORD0002" in n))
        assert got.keys() == files.keys() and all((v is None) == ("WORD0002" not in k) for k, v in got.items())
    print("kp_zip self-check OK")
