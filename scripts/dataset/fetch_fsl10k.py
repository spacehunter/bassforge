"""Fetch the licence-safe, on-topic loops of the Freesound Loop Dataset (FSL10K) by HTTP Range.

Usage: python -I scripts/dataset/fetch_fsl10k.py [--workers 4] [--limit N]
Writes  $BASSFORGE_DATA/raw/fsl10k/audio/<freesound_id>.wav  and  raw/fsl10k/selected.jsonl
Only CC0 / CC-BY members that pass bassforge.dataset.fsl_rules.candidate_category are downloaded.
"""
import argparse
import json
import struct
import sys
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bassforge.dataset import DATA  # noqa: E402
from bassforge.dataset.fsl_rules import candidate_category  # noqa: E402
from bassforge.dataset.remote_zip import RangeFile  # noqa: E402

URL = "https://zenodo.org/api/records/3967852/files/FSL10K.zip/content"


_local = threading.local()


def fetch_member(url, size, info, out):
    if out.exists() and out.stat().st_size > 0:
        return "cached"
    if not hasattr(_local, "rf"):
        _local.rf = RangeFile(url, size=size)  # one session per thread, no HEAD per member
    rf = _local.rf
    hdr = rf.get(info.header_offset, info.header_offset + 30)
    n, m = struct.unpack("<HH", hdr[26:30])
    start = info.header_offset + 30 + n + m
    raw = rf.get(start, start + info.compress_size)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(raw, -15)
    if zlib.crc32(raw) & 0xFFFFFFFF != info.CRC:
        raise IOError(f"crc mismatch {info.filename}")
    tmp = out.with_suffix(".part")
    tmp.write_bytes(raw)
    tmp.rename(out)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = DATA / "raw" / "fsl10k"
    (root / "audio").mkdir(parents=True, exist_ok=True)
    zf = RangeFile(URL)
    z = zipfile.ZipFile(zf)
    infos = {i.filename: i for i in z.infolist()}
    mpath = root / "metadata.json"
    if not mpath.exists():
        mpath.write_bytes(z.read("metadata.json"))
    meta = json.load(open(mpath))
    wav_by_id = {Path(n).stem.split("_")[0]: n for n in infos if n.endswith(".wav")}
    sel = []
    for sid, m in meta.items():
        cat = candidate_category(m)
        if cat and str(sid) in wav_by_id:
            sel.append((str(sid), cat, m))
    if a.limit:
        sel = sel[: a.limit]
    print(f"{len(sel)} candidate loops", flush=True)
    with open(root / "selected.jsonl", "w") as f:
        for sid, cat, m in sel:
            f.write(json.dumps({"id": sid, "cat": cat, "member": wav_by_id[sid], **m}) + "\n")

    def job(item):
        sid, _, _ = item
        try:
            return fetch_member(URL, zf.size, infos[wav_by_id[sid]], root / "audio" / f"{sid}.wav")
        except Exception as e:  # keep going; a rerun retries
            return f"fail {sid}: {e}"

    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(job, sel):
            done += 1
            if r.startswith("fail"):
                print(r, flush=True)
            if done % 50 == 0:
                print(f"{done}/{len(sel)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
