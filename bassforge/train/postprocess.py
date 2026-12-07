"""Turn raw generations into Blackbox-ready model clips for `bassforge kit`.

Usage: python bassforge/train/postprocess.py <gen_dir> [<gen_dir> ...] --out <model_dir> [--licence "..."]

Per clip (44.1 kHz from generate.py -> 48 kHz / 24-bit):
  * loops: measure the tempo on a beat grid (comb over onset strength, 114-130 BPM). Within 0.1 %
    of 122 it is cut as is; within 3 % it is tape-resampled to exactly 122 BPM; further off, or no
    clear beat, the clip is dropped. The cut starts on the beat grid (at most 80 ms in, phase taken within an 8th note), is exactly
    4 bars long (bassforge.tones.synth.loop_length), and the 5 ms after the cut is crossfaded into
    the head so the loop seam is continuous. Dropped as broken if the seam still jumps, or if the
    last bar is much quieter than the first (the loop dies away).
  * one-shots: leading silence trimmed (2 ms pre-roll), tail trimmed at -60 dB, 1 ms / 20 ms fades.
  * all: DC removed (5 Hz high-pass), peak normalised to -1.1 dBTP (4x oversampled), automatic
    rejects for silence, flat-topped clipping, broadband noise and missing low end.
These rejects only catch broken clips; they say nothing about quality. Joe grades by ear.

Writes <model_dir>/<folder>/<name>.wav, <model_dir>/manifest.csv (file, licence, description,
section, variant) and <model_dir>/rejects.json.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bassforge.audio import apply_fades, true_peak_db, write_wav  # noqa: E402
from bassforge.tones.synth import loop_length  # noqa: E402

SR = 48000
BPM = 122.0
LICENCE = "Stable Audio Open 1.0 (Stability AI Community License) + Bassforge LoRA on CC0/CC-BY data"
KEY_ABBR = {"minor": "m", "major": ""}
SECTION_NAMES = {"grooves": "DH_Groove", "basslines": "DH_Bassline", "atmos": "DH_Atmos", "drops": "Drop",
                 "sweeps": "Swp", "pressure": "Bass_Pressure", "extreme": "Bass_Extreme",
                 "powerful": "Bass_Powerful", "clean": "Bass_Clean", "subhits": "Sub", "lowfreq": "LF"}


def to48(x, sr):
    import soxr
    return x if sr == SR else soxr.resample(x, sr, SR, quality="VHQ")


def band_share(x, lo, hi):
    m = x.mean(1)
    spec = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2
    f = np.fft.rfftfreq(len(m), 1 / SR)
    tot = spec[(f >= 15)].sum() + 1e-20
    return float(spec[(f >= lo) & (f < hi)].sum() / tot)


def flat_top_runs(x, min_run=4):
    """Count runs of >= min_run identical samples near the peak (hard digital clipping)."""
    a = np.abs(x).max(1)
    pk = a.max()
    near = a > 0.95 * pk
    flat = np.r_[False, np.abs(np.diff(a)) < 1e-6] & near
    runs, cur = 0, 0
    for v in flat:
        cur = cur + 1 if v else 0
        if cur == min_run:
            runs += 1
    return runs


def noise_flat(x):
    m = x.mean(1)
    n = 2048
    if len(m) < 4 * n:
        return 0.0
    fr = np.lib.stride_tricks.sliding_window_view(m, n)[:: n // 2] * np.hanning(n)
    s = np.abs(np.fft.rfft(fr, axis=1)) + 1e-9
    loud = fr.std(1) > 0.25 * fr.std(1).max()
    s = s[loud]
    return float(np.median(np.exp(np.log(s).mean(1)) / s.mean(1)))


def onset_env(x, hop=256):
    import librosa
    return librosa.onset.onset_strength(y=x.mean(1).astype(np.float32), sr=SR, hop_length=hop), hop


def beat_grid(x):
    """(bpm, phase_s, confidence) on a quarter-note comb, 114-130 BPM. 122 BPM wins when its
    comb score is within 85 % of the best tempo's (syncopated basslines fit odd tempos a bit)."""
    env, hop = onset_env(x)
    env = np.maximum.reduce([env, np.r_[env[1:], 0], np.r_[0, env[:-1]]])  # +-1 frame tolerance
    fps = SR / hop
    t = np.arange(len(env))
    best, at122 = (0, 0, 0), (0, 0, 0)
    for bpm in np.arange(114, 130.01, 0.05):
        period = fps * 60 / bpm
        for ph in np.arange(0, period, 1.0):
            pos = np.arange(ph, len(env) - 1, period)
            sc = np.interp(pos, t, env).mean()
            if sc > best[0]:
                best = (sc, bpm, ph / fps)
            if abs(bpm / BPM - 1) <= 0.003 and sc > at122[0]:
                at122 = (sc, bpm, ph / fps)
    if at122[0] >= 0.85 * best[0]:
        best = at122
    conf = best[0] / (env.mean() + 1e-9)
    bpm, phase = refine_tempo(x, best[1], best[2])
    return bpm, phase, conf


def refine_tempo(x, bpm, phase):
    """Least-squares fit of onset times against the beat grid. The comb alone reads 0.05-0.15 BPM
    low; 0.2 % is ~20 ms over 4 bars, a flam at the loop point. The fit is within 0.01 BPM on
    synthetic click tracks. Returns the comb estimate if fewer than 6 onsets sit on the grid."""
    import librosa
    hop = 64
    m = x.mean(1).astype(np.float32)
    env = librosa.onset.onset_strength(y=m, sr=SR, hop_length=hop)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=hop, units="time")
    strength = np.interp(on * SR / hop, np.arange(len(env)), env)
    on = on[strength >= np.median(strength)] if len(on) > 8 else on
    period = 60 / bpm
    k = np.round((on - phase) / period)
    near = np.abs(on - (phase + k * period)) < 0.03
    if near.sum() < 6 or len(np.unique(k[near])) < 6:
        return bpm, phase
    b, a = np.polyfit(k[near], on[near], 1)
    return 60 / b, a



def process_loop(x, strict_grid=True):
    bpm, phase, conf = beat_grid(x)
    info = {"bpm_measured": round(float(bpm), 2), "beat_conf": round(float(conf), 2)}
    if conf < 1.4:
        return None, "no-clear-beat", info
    dev = bpm / BPM - 1
    if abs(dev) > 0.03:
        return None, f"tempo-{bpm:.1f}", info
    if abs(dev) > 0.001:  # tape-resample to exactly 122 BPM (0.1 % = 0.02 semitone)
        import soxr
        x = soxr.resample(x, SR * BPM / bpm, SR, quality="VHQ")
        phase = phase * bpm / BPM
        info["stretched"] = round(BPM / bpm, 4)
    # house puts hats and bass on the offbeat, so the comb often locks half a beat late; the
    # model learned loops that start on the downbeat, so only the phase within an 8th counts
    eighth = 30 / BPM
    phase = phase % eighth
    if phase > eighth - 0.015:  # first beat a hair before 0: start at 0
        phase = 0.0
    if phase > 0.08:
        if strict_grid:  # drum grooves: the kick grid must line up with the start
            return None, f"off-grid-{phase * 1000:.0f}ms", info
        phase = 0.0  # basslines/pads: syncopated notes; trust the trained downbeat-at-0 start
        info["grid"] = "start-0"
    start = int(round(phase * SR))
    n = loop_length(4, BPM)
    xf = int(0.005 * SR)
    if len(x) < start + n + xf:
        return None, "too-short", info
    y = x[start:start + n].copy()
    tail = x[start + n:start + n + xf]
    r = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, xf)))[:, None]
    y[:xf] = y[:xf] * r + tail * (1 - r)
    # broken-loop checks: seam jump, and the loop dying away
    d = np.abs(np.diff(y, axis=0)).max(1)
    jump = np.abs(y[0] - y[-1]).max()
    if jump > 4 * np.percentile(d, 99.5) + 1e-4:
        return None, "seam-jump", info
    bar = n // 4
    rms = [np.sqrt((y[i * bar:(i + 1) * bar] ** 2).mean()) for i in range(4)]
    if rms[3] < 0.3 * rms[0] or rms[0] < 0.3 * max(rms):
        return None, "dies-away" if rms[3] < 0.3 * rms[0] else "late-start", info
    return y, None, info


def process_oneshot(x):
    a = np.abs(x).max(1)
    pk = a.max()
    on = np.argmax(a > pk * 10 ** (-40 / 20))
    k = int(0.02 * SR)
    env = np.convolve(a, np.ones(k) / k, mode="same")
    above = np.nonzero(env > pk * 10 ** (-60 / 20))[0]
    end = min(len(x), above[-1] + int(0.05 * SR)) if len(above) else len(x)
    start = max(0, on - int(0.002 * SR))
    y = x[start:end]
    if len(y) < int(0.15 * SR):
        return None, "too-short", {}
    return apply_fades(y, 1.0, 20.0, sr=SR), None, {"trim_start_ms": round(start / SR * 1000, 1)}


def clip_name(rec, prev_run=None):
    base = SECTION_NAMES[rec["section"]]
    p = rec["prompt"]
    tag = ""
    import re
    m = re.search(r"key of ([A-G][#b]?) (major|minor)", p)
    n = re.search(r"tuned to ([A-G][#b]?-?\d)", p)
    if rec["section"] == "sweeps":
        tag = "Rise" if ("rising" in p or "riser" in p) else "Fall"
    elif rec["section"] == "subhits":
        tag = "808" if "808" in p else "Hit"
    elif rec["section"] == "lowfreq":
        tag = "Rumble" if "rumble" in p else "Drone"
    parts = [base] + ([tag] if tag else [])
    if m:
        parts.append(m.group(1).replace("#", "s") + KEY_ABBR[m.group(2)])
    elif n:
        parts.append(n.group(1).replace("#", "s"))
    parts.append(rec["id"].rsplit("_", 1)[1])
    if rec["variant"].startswith("BASE"):
        parts.append("BASE")
    elif prev_run and f" {prev_run} " in f" {rec['variant']} ":
        parts.append("R1")  # the previous LoRA run on the same prompt + seed
    return "_".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--licence", default=LICENCE)
    ap.add_argument("--max-per-section", type=int, default=12)
    ap.add_argument("--prev-run", help="LoRA run name whose clips get the _R1 suffix (three-way A/B/C pages)")
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    hp = butter(2, 5, btype="highpass", fs=SR, output="sos")
    rows, rejects, kept = [], [], {}
    for gd in a.gen_dirs:
        recs = {}
        for line in open(Path(gd).expanduser() / "gen.jsonl"):
            r = json.loads(line)
            recs[r["id"]] = r
        for r in sorted(recs.values(), key=lambda r: r["id"]):
            x, sr = sf.read(r["file"], dtype="float64", always_2d=True)
            x = sosfiltfilt(hp, to48(x, sr), axis=0)
            reason, info = None, {}
            rms = 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12)
            if np.abs(x).max() < 0.02 or rms < -45:
                reason = "silent"
            elif flat_top_runs(x) > 30:
                reason = "clipped"
            elif noise_flat(x) > 0.5:
                reason = "white-noise"
            else:
                lo = {"grooves": (20, 150, 0.05), "lowfreq": (15, 80, 0.4)}.get(r["section"], (20, 120, 0.12))
                share = band_share(x, lo[0], lo[1])
                info["low_share"] = round(share, 3)
                if share < lo[2]:
                    reason = "no-low-end"
            if reason is None:
                if r["loop"]:
                    y, reason, more = process_loop(x, strict_grid=r["section"] == "grooves")
                else:
                    y, reason, more = process_oneshot(x)
                info.update(more)
            key = (r["section"], r["variant"])
            if reason is None and kept.get(key, 0) >= a.max_per_section:
                reason = "over-section-cap"
            if reason:
                rejects.append({"id": r["id"], "variant": r["variant"], "reason": reason, **info})
                print(f"  REJECT {r['variant'][:4]} {r['id']:<14} {reason} {info}")
                continue
            y = y * 10 ** ((-1.1 - true_peak_db(y)) / 20)
            name = clip_name(r, a.prev_run)
            dst = out / r["folder"] / f"{name}.wav"
            write_wav(dst, y, SR, loop=r["loop"])
            kept[key] = kept.get(key, 0) + 1
            rows.append({"file": dst.name, "licence": a.licence, "description": r["prompt"],
                         "section": r["label"], "variant": r["variant"]})
            print(f"  keep   {r['variant'][:4]} {r['id']:<14} -> {r['folder']}/{dst.name} {info}")
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["file", "licence", "description", "section", "variant"])
        w.writeheader()
        w.writerows(rows)
    json.dump(rejects, open(out / "rejects.json", "w"), indent=1)
    print(f"kept {len(rows)}, rejected {len(rejects)}")


if __name__ == "__main__":
    main()
