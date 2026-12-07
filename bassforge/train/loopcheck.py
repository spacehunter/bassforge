"""Automatic loop checks for round 2: are drums gone, is there bass below 120 Hz, does the tempo hold.

These are measurements, not a quality score: they catch the faults Joe heard in Batch01 (drums in
basslines, atmospheric loops without bass). Joe judges by ear.

  drum_hf      percussive (HPSS) energy at 2-12 kHz (hats, claps, snares), dB relative to the whole clip
  drum_kick    share of the 30-120 Hz energy that is percussive (kick drums; bass notes are harmonic)
  drum_onsets  onsets per second in the 2-12 kHz percussive band (a hi-hat pattern gives 2-8/s)
  low120       share of energy at 20-120 Hz (of everything above 15 Hz)
  tempo        drift: lag (ms) that best aligns the onsets of bars 3-4 with bars 1-2, minus exactly 2 bars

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


def tempo_drift_ms(x, sr, bpm=122.0, search_ms=80):
    """Does the tempo hold over the loop? The onset pattern of bars 3-4 is aligned with bars 1-2: at a
    steady 122 BPM the best lag is exactly 2 bars. Returns (drift in ms, correlation at that lag);
    drift is None when the halves don't repeat enough to tell (correlation < 0.3)."""
    import librosa
    hop = 128
    env = librosa.onset.onset_strength(y=x.mean(1).astype(np.float32), sr=sr, hop_length=hop)
    two_bars = 8 * 60 / bpm * sr / hop
    n = int(two_bars) - int(search_ms / 1000 * sr / hop) - 1
    a = env[:n] - env[:n].mean()
    best = (-2, 0)
    for lag in range(int(two_bars) - int(search_ms / 1000 * sr / hop), int(two_bars) + int(search_ms / 1000 * sr / hop) + 1):
        b = env[lag:lag + n]
        if len(b) < n:
            break
        b = b - b.mean()
        c = float((a * b).sum() / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-12))
        if c > best[0]:
            best = (c, lag)
    c, lag = best
    if c < 0.3:
        return None, round(c, 2)
    return round((lag - two_bars) * hop / sr * 1000, 1), round(c, 2)


TEMPO_DRIFT_MAX_MS = 12  # one onset-frame step is 2.7 ms; 12 ms over 2 bars is 0.3 %


def check_file(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    r = {"file": str(path), **measure(x, sr)}
    r["tempo_drift_ms"], r["tempo_corr"] = tempo_drift_ms(x, sr)
    r["drums"] = drums_present(r)
    r["bass"] = r["low120"] >= LOW120_MIN
    r["tempo_holds"] = r["tempo_drift_ms"] is not None and abs(r["tempo_drift_ms"]) <= TEMPO_DRIFT_MAX_MS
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
              f"low120 {r['low120']:.2f} drift {r['tempo_drift_ms']} ms {'DRUMS' if r['drums'] else ''} "
              f"{'' if r['bass'] else 'NO-BASS'}")
    if js:
        json.dump(res, open(js, "w"), indent=1)


if __name__ == "__main__":
    main()
