"""Render Bassforge's procedural CC0 bass one-shots into $BASSFORGE_DATA/raw/synth/.

Usage: python -I scripts/dataset/render_synth.py [--scale 1.0]
Counts per generator are fixed (times --scale); seeds are recorded so every clip is reproducible.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bassforge.dataset import DATA, synth  # noqa: E402

COUNTS = {"808": 90, "sub_hit": 70, "drop": 110, "sweep": 80, "riser": 60, "pressure": 100}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    out = DATA / "raw" / "synth"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for gi, (gen, n) in enumerate(COUNTS.items()):
        for i in range(int(n * a.scale)):
            seed = 100000 * (gi + 1) + i
            audio, m = synth.GENERATORS[gen](np.random.default_rng(seed))
            cid = f"syn_{gen}_{i:03d}"
            sf.write(out / f"{cid}.wav", audio, synth.SR, subtype="PCM_24")
            rows.append({"id": cid, "gen": gen, "seed": seed, **m})
    with open(out / "synth.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "clips")


if __name__ == "__main__":
    main()
