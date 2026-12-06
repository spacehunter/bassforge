"""Catch obvious failures only (NOT a quality score): silence, clipping, broadband noise,
sustained narrow-band ringing, no attack. Prints one line per file plus a FAIL count.

Usage: python listen_proxy.py <dir_with_wavs> [--json out.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def check(path):
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    m = a.mean(1)
    flags = []
    peak = float(np.abs(a).max())
    rms = float(np.sqrt((m ** 2).mean()) + 1e-12)
    if peak < 0.02 or rms < 0.003:
        flags.append("silent")
    if (np.abs(a) > 0.985).mean() > 0.002:
        flags.append("clipping")
    n = 2048
    if len(m) >= n * 4:
        frames = np.lib.stride_tricks.sliding_window_view(m, n)[:: n // 2] * np.hanning(n)
        spec = np.abs(np.fft.rfft(frames, axis=1)) + 1e-9
        loud = frames.std(1) > 0.25 * frames.std(1).max()
        if loud.sum() >= 3:
            s = spec[loud]
            flat = np.exp(np.log(s).mean(1)) / s.mean(1)  # spectral flatness
            if np.median(flat) > 0.5:
                flags.append("white-noise")
            # ringing: one bin holds a large share of energy across most loud frames, same bin
            lo = int(300 * n / sr)  # ignore sub-bass: only metallic/tonal ringing counts
            s = s[:, lo:]
            top = s.argmax(1) + lo
            share = s.max(1) ** 2 / (s ** 2).sum(1)  # share of energy above 300 Hz
            vals, counts = np.unique(top, return_counts=True)
            if counts.max() / len(top) > 0.7 and np.median(share) > 0.25 and len(top) > 8:
                flags.append(f"ringing@{vals[counts.argmax()] * sr / n:.0f}Hz")
        env = np.abs(m)
        k = int(0.01 * sr)
        env = np.convolve(env, np.ones(k) / k, mode="same")
        if env[: int(0.25 * sr)].max() < 0.2 * env.max():
            flags.append("late-onset")
    return {"file": Path(path).name, "sec": round(len(m) / sr, 2), "peak": round(peak, 3),
            "rms_db": round(20 * np.log10(rms), 1), "flags": flags}


def main():
    d = Path(sys.argv[1])
    res = [check(p) for p in sorted(d.glob("*.wav"))]
    bad = [r for r in res if r["flags"]]
    for r in res:
        print(f"  {r['file']:<28} {r['sec']:>5}s rms {r['rms_db']:>6} dB  {' '.join(r['flags'])}")
    print(f"listen-proxy {d.name}: {len(bad)}/{len(res)} flagged")
    if "--json" in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
