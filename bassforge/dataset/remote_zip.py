"""Read members of a remote ZIP over HTTP Range requests, without downloading the whole archive.

Zenodo throttles a single full download of the 8.8 GB FSL10K archive to well under 1 MB/s,
and we only want the CC0 members, so we read the central directory and fetch just those.
"""
import io
import time

import requests

UA = "bassforge-dataset/0.1 (+https://github.com/spacehunter/bassforge)"


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range with a small block cache."""

    def __init__(self, url, block=1 << 20, session=None, size=None):
        self.url = url
        self.s = session or requests.Session()
        self.s.headers["User-Agent"] = UA
        if size is None:
            for attempt in range(8):
                r = self.s.head(url, allow_redirects=True, timeout=60)
                if r.status_code != 429:
                    break
                time.sleep(int(r.headers.get("retry-after", 30)) + 1)
            r.raise_for_status()
            size = int(r.headers["content-length"])
        self.size = size
        self.pos = 0
        self.block = block
        self.cache = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def get(self, start, end):
        """Bytes [start, end) with retries."""
        for attempt in range(12):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == end - start:
                    return r.content
                if r.status_code in (403, 429, 503):
                    time.sleep(int(r.headers.get("retry-after", 0) or 30 * (attempt + 1)) + 1)
                    continue
                r.raise_for_status()
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
        raise IOError(f"range {start}-{end} failed")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n > 4 * self.block:  # big member read: fetch directly
            data = self.get(self.pos, self.pos + n)
        else:
            out = bytearray()
            p = self.pos
            while len(out) < n:
                b = p // self.block
                if b not in self.cache:
                    if len(self.cache) > 64:
                        self.cache.clear()
                    s = b * self.block
                    self.cache[b] = self.get(s, min(self.size, s + self.block))
                chunk = self.cache[b][p - b * self.block:]
                take = chunk[: n - len(out)]
                out += take
                p += len(take)
            data = bytes(out)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)
