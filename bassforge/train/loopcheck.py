"""Automatic loop checks for round 2: are drums gone, is there bass below 120 Hz, does the tempo hold.

These are measurements, not a quality score: they catch the faults Joe heard in Batch01 (drums in
basslines, atmospheric loops without bass). Joe judges by ear.

  drum_hf      percussive (HPSS) energy at 2-12 kHz (hats, claps, snares), dB relative to the whole clip
  drum_kick    share of the 30-120 Hz energy that is percussive (kick drums; bass notes are harmonic)
  drum_onsets  onsets per second in the 2-12 kHz percussive band (a hi-hat pattern gives 2-8/s)
  low120       share of energy at 20-120 Hz (of everything above 15 Hz)
  tempo        per-bar tempo drift: onset grid fitted per 2-bar half, BPM of each half

Usage: python -m bassforge.train.loopcheck <dir or wav> [...] [--json out.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

N_FFT, HOP = 2048, 512

# thresholds calibrated on the training clips against Demucs' drum stem (docs/training-plan.md §9)
DRUM_HF_MAX = -24.0      # dB
DRUM_ONSETS_MAX = 1.5    # per second
DRUM_KICK_MAX = 0.45
LOW120_MIN = 0.20


def _hpss(m, sr):
    import librosa
    S = np.abs(librosa.stft(m, n_fft=N_FFT, hop_length=HOP))
    H, P = librosa.decompose.hpss(S, margin=2.0)
    return S, H, P, librosa.fft_frequencies(sr=sr, n_fft=N_FFT)


def measure(x, sr):
    """x: (n, ch) float. Returns a dict of the measurements above."""
    import librosa
    m = x.mean(1).astype(np.float32) if x.ndim == 2 else x.astype(np.float32)
    S, H, P, f = _hpss(m, sr)
    tot = (S[f >= 15] ** 2).sum() + 1e-20
    hf = (f >= 2000) & (f < 12000)
    lo = (f >= 30) & (f < 120)
    p_hf = (P[hf] ** 2).sum()
    lo_e = (H[lo] ** 2).sum() + (P[lo] ** 2).sum() + 1e-20
    env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(P[hf] + 1e-9), sr=sr, hop_length=HOP)
    # count onsets that are loud in absolute terms: a 2-12 kHz hit at least 1 % of the clip's frame energy
    frame_e = (S[f >= 15] ** 2).sum(0) + 1e-20
    hit = (P[hf] ** 2).sum(0) / frame_e
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP, units="frames")
    on = [o for o in on if hit[min(o + 1, len(hit) - 1)] > 0.01]
    secs = len(m) / sr
    return {
        "drum_hf": round(float(10 * np.log10(p_hf / tot + 1e-12)), 1),
        "drum_kick": round(float((P[lo] ** 2).sum() / lo_e), 3),
        "drum_onsets": round(len(on) / secs, 2),
        "low120": round(float((S[(f >= 20) & (f < 120)] ** 2).sum() / tot), 3),
    }


def drums_present(r):
    return r["drum_hf"] > DRUM_HF_MAX or r["drum_onsets"] > DRUM_ONSETS_MAX or r["drum_kick"] > DRUM_KICK_MAX


def tempo_halves(x, sr, bpm=122.0):
    """BPM of the first and second 2-bar halves (onset grid fit). Holds if both are within 0.5 %."""
    import librosa
    out = []
    n = len(x) // 2
    for part in (x[:n], x[n:]):
        m = part.mean(1).astype(np.float32)
        env = librosa.onset.onset_strength(y=m, sr=sr, hop_length=64)
        on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=64, units="time")
        if len(on) < 6:
            out.append(None)
            continue
        period = 60 / bpm
        # best phase on the 122 grid, then least squares on the onsets near it
        phases = np.linspace(0, period, 64, endpoint=False)
        err = [np.abs(((on - p + period / 2) % period) - period / 2).mean() for p in phases]
        ph = phases[int(np.argmin(err))]
        k = np.round((on - ph) / period)
        near = np.abs(on - (ph + k * period)) < 0.03
        if near.sum() < 5 or len(np.unique(k[near])) < 4:
            out.append(None)
            continue
        b, _ = np.polyfit(k[near], on[near], 1)
        out.append(round(60 / b, 2))
    return out


def check_file(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    r = {"file": str(path), **measure(x, sr)}
    r["tempo_halves"] = tempo_halves(x, sr)
    r["drums"] = drums_present(r)
    r["bass"] = r["low120"] >= LOW120_MIN
    th = [t for t in r["tempo_halves"] if t]
    r["tempo_holds"] = len(th) == 2 and all(abs(t / 122 - 1) < 0.005 for t in th)
    return r


def main():
    paths = []
    args = [a for a in sys.argv[1:]]
    js = None
    if "--json" in args:
        js = args[args.index("--json") + 1]
        args = args[: args.index("--json")]
    for a in args:
        p = Path(a)
        paths += sorted(p.rglob("*.wav")) if p.is_dir() else [p]
    res = [check_file(p) for p in paths]
    for r in res:
        print(f"{Path(r['file']).name:<44} hf {r['drum_hf']:>6} kick {r['drum_kick']:.2f} on/s {r['drum_onsets']:>5} "
              f"low120 {r['low120']:.2f} tempo {r['tempo_halves']} {'DRUMS' if r['drums'] else ''} "
              f"{'' if r['bass'] else 'NO-BASS'}")
    if js:
        json.dump(res, open(js, "w"), indent=1)


if __name__ == "__main__":
    main()
