"""Split the loop training clips into stems with Demucs (htdemucs) and measure what is in them.

Runs over the bassline, atmos_bass and deep_house_groove clips of the training manifest and writes,
per clip, `<out>/<category>/<id>/{drums,bass,other,vocals}.flac` (44.1 kHz, 24-bit) plus one JSON
line of stem energies to `<out>/stems.jsonl`. Nothing here decides what is kept: see
`scripts/dataset/build_run2_loops.py`.

GPU only when no other training job is running (check nvidia-smi first); `--device cpu` otherwise.
Usage: ~/bassforge-data/venv-demucs/bin/python -I scripts/dataset/separate_loops.py \
          --manifest ~/bassforge-data/manifest_train.jsonl --out ~/bassforge-data/stems [--device cuda]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

CATS = ("bassline", "atmos_bass", "deep_house_groove")
MODEL = "htdemucs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cats", nargs="*", default=list(CATS))
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(Path(a.manifest).expanduser())]
    rows = [r for r in rows if r["category"] in a.cats]
    done = set()
    log_path = out / "stems.jsonl"
    if log_path.exists():
        done = {json.loads(line)["id"] for line in open(log_path)}
    model = get_model(MODEL)
    model.eval().to(a.device)
    sr = model.samplerate  # 44100, same as the training clips
    log = open(log_path, "a")
    t0, n = time.time(), 0
    for r in rows:
        if r["id"] in done:
            continue
        x, fsr = sf.read(r["path"], dtype="float32", always_2d=True)
        assert fsr == sr, (r["path"], fsr)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, 1)
        wav = torch.from_numpy(x.T.copy())
        ref = wav.mean(0)
        mu, sd = ref.mean(), ref.std() + 1e-8
        with torch.no_grad():
            src = apply_model(model, ((wav - mu) / sd)[None].to(a.device), shifts=1, split=True,
                              overlap=0.25, progress=False)[0]
        src = (src * sd + mu).cpu().numpy()  # (4, 2, n)
        d = out / r["category"] / r["id"]
        d.mkdir(parents=True, exist_ok=True)
        rec = {"id": r["id"], "category": r["category"], "path": r["path"],
               "mix_rms": float(np.sqrt((x ** 2).mean()))}
        for name, s in zip(model.sources, src):
            sf.write(d / f"{name}.flac", s.T, sr, subtype="PCM_24")
            rec[f"{name}_rms"] = float(np.sqrt((s ** 2).mean()))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        n += 1
        if n % 50 == 0:
            print(f"{n} clips, {(time.time() - t0) / n:.2f} s/clip", flush=True)
    print(f"done: {n} new clips", flush=True)


if __name__ == "__main__":
    main()
