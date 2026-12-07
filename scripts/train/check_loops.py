"""Round-2 loop checks on a batch's post-processed loops, per section and model (new LoRA, previous
LoRA, base): are the drums gone (Demucs drum-stem share + the 2-12 kHz transient measure), is
there bass below 120 Hz, does the tempo hold (bars 3-4 line up with bars 1-2 at exactly 2 bars of 122 BPM, within 12 ms).

Measurements only, not quality: Joe judges by ear.
Usage: ~/bassforge-data/venv-demucs/bin/python -I scripts/train/check_loops.py <batch dir> [--device cpu]
Reads <batch>/review/loops/*.wav + <batch>/review/manifest.csv, writes <batch>/loopcheck_summary.json
and prints a table.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bassforge.train import loopcheck  # noqa: E402

DRUM_SHARE_MAX = 0.05  # Demucs drum stem below 5 % of the energy: "no drums"
SEC_IDS = {"Deep house grooves": "grooves_", "Deep house basslines": "basslines_", "Atmospheric bass": "atmos_"}


def variant_of(name):
    return "base" if re.search(r"_BASE$", name) else "run1" if re.search(r"_R1$", name) else "run2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    b = Path(a.batch).expanduser()
    rows = list(csv.DictReader(open(b / "review" / "manifest.csv")))
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    model = get_model("htdemucs").eval().to(a.device)
    res = []
    for r in rows:
        p = b / "review" / "loops" / r["file"]
        if not p.exists():
            continue
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        m = loopcheck.measure(x, sr)
        m["tempo_drift_ms"], m["tempo_corr"] = loopcheck.tempo_drift_ms(x, sr)
        import soxr
        y = soxr.resample(x, sr, model.samplerate) if sr != model.samplerate else x
        if y.shape[1] == 1:
            y = np.repeat(y, 2, 1)
        w = torch.from_numpy(y.T.copy())
        mu, sd = w.mean(), w.std() + 1e-8
        with torch.no_grad():
            s = apply_model(model, ((w - mu) / sd)[None].to(a.device), shifts=1, split=True, progress=False)[0]
        e = {n: float((s[i] ** 2).sum()) for i, n in enumerate(model.sources)}
        tot = sum(e.values()) + 1e-12
        res.append({"file": r["file"], "section": r["section"], "variant": variant_of(Path(r["file"]).stem),
                    "drum_share": round(e["drums"] / tot, 3), "bass_share": round(e["bass"] / tot, 3), **m,
                    "no_drums": e["drums"] / tot < DRUM_SHARE_MAX,
                    "bass_below_120": m["low120"] >= loopcheck.LOW120_MIN,
                    "tempo_holds": m["tempo_drift_ms"] is not None
                    and abs(m["tempo_drift_ms"]) <= loopcheck.TEMPO_DRIFT_MAX_MS})
    rej = json.load(open(b / "review" / "rejects.json")) if (b / "review" / "rejects.json").exists() else []
    for r in rej:  # rejected renders count against their model: e.g. no low end, no clear beat
        r["variant"] = "base" if r["variant"].startswith("BASE") else "run1" if " bf_run1 " in f" {r['variant']} " else "run2"
    json.dump({"loops": res, "rejects": rej}, open(b / "loopcheck_summary.json", "w"), indent=1)
    secs = sorted({r["section"] for r in res})
    print(f"{'section':<22}{'model':<6}{'n':>3}  {'no drums':>9} {'drum% med':>9} {'bass<120':>9} "
          f"{'low120 med':>10} {'tempo ok':>9}  rejected renders")
    for s in secs:
        for v in ("run2", "run1", "base"):
            g = [r for r in res if r["section"] == s and r["variant"] == v]
            if not g:
                continue
            print(f"{s:<22}{v:<6}{len(g):>3}  {sum(r['no_drums'] for r in g):>9} "
                  f"{100 * np.median([r['drum_share'] for r in g]):>8.1f}% {sum(r['bass_below_120'] for r in g):>9} "
                  f"{np.median([r['low120'] for r in g]):>10.2f} {sum(r['tempo_holds'] for r in g):>9}  "
                  + " ".join(x["reason"] for x in rej if x["variant"] == v and x["id"].startswith(SEC_IDS.get(s, "?"))))


if __name__ == "__main__":
    main()
