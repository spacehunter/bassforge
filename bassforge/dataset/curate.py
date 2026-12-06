"""Curate sources into training clips: quality gates, audio-based category, tempo, slicing, captions.

Training format (Stable Audio Open 1.0): 44.1 kHz stereo, 24-bit WAV.
Loops become whole-bar segments (4 bars by default; shorter loops are tiled, since they are loops).
Loops within +-3.5 % of 122 BPM are resampled to exactly 122 BPM (tape-style; <= 0.6 semitone);
others keep their tempo and the caption says it.
"""
import hashlib
import math

import numpy as np
import soundfile as sf

from . import analysis as an

SR = 44100
TARGET_BPM = 122.0
STRETCH_TOL = 0.035
LOOP_BARS = 4
MAX_SEGS_PER_SOURCE = 3
MAX_ONESHOT_SEC = 8.9  # fits the 192-frame (8.92 s) training window

CATEGORY_TEXT = {
    "deep_house_groove": "drum groove",
    "bassline": "bassline loop",
    "atmos_bass": "atmospheric pad with bass",
    "sub_hit": "sub bass hit",
    "bass_oneshot": "analog bass one-shot",
    "bass_drop": "bass drop",
    "bass_sweep": "bass sweep",
    "bass_pressure": "sustained pressure bass",
}
GENRE_WORDS = ["deep house", "house", "minimal", "techno", "tech house", "garage", "disco", "dub", "acid", "electro"]
TAG_WORDS = {"acid": "acid", "303": "303 acid", "reese": "reese", "wobble": "wobble", "dub": "dub",
             "chords": "chords", "chord": "chords", "rhodes": "rhodes", "organ": "organ", "funky": "funky",
             "shuffle": "shuffled", "swing": "swing", "groovy": "groovy", "dark": "dark", "warm": "warm",
             "analog": "analog", "moog": "analog", "fm": "fm", "detuned": "detuned"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    info = sf.info(path)
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    return x[:, :2], sr, info


def to_sr(x, sr, ratio=1.0):
    """Resample to 44.1 kHz; ratio > 1 speeds the audio up (tape-style)."""
    import soxr
    if sr == SR and ratio == 1.0:
        return x
    return soxr.resample(x, sr * ratio, SR, quality="VHQ").astype(np.float32)


def trim_tail(x, thresh_db=-60):
    lvl = np.abs(x).max(1)
    idx = np.where(lvl > 10 ** (thresh_db / 20))[0]
    if len(idx) == 0:
        return x[:0]
    return x[idx[0]: idx[-1] + int(0.05 * SR)]


def normalise(x, kind):
    """Loops to about -14 LUFS (peak <= -1 dBFS); one-shots peak to -1 dBFS."""
    if kind == "loop":
        import pyloudnorm as pyln
        try:
            lufs = pyln.Meter(SR).integrated_loudness(x)
            if np.isfinite(lufs):
                x = x * 10 ** ((-14 - lufs) / 20)
        except ValueError:
            pass
    p = np.abs(x).max() + 1e-9
    if kind != "loop" or p > 10 ** (-1 / 20):
        x = x * (10 ** (-1 / 20) / p)
    return x.astype(np.float32)


def genre_of(item):
    if item["source"] == "waivops_edm_hse":
        return "house"
    t = set(item["tags"]) | set(item["name"].lower().replace("_", " ").replace("-", " ").split())
    if "deep" in t and "house" in t or "deephouse" in t or "deep-house" in t:
        return "deep house"
    for g in ["house", "tech-house", "minimal", "techno", "garage", "disco", "dub", "electro"]:
        if g in t:
            return g.replace("-", " ")
    return None


def decide_category(item, f, perc):
    """Audio-checked category, or (None, reason)."""
    tc = item["text_cat"]
    if item["kind"] == "oneshot":
        return tc, None
    if item["source"] == "waivops_edm_hse":  # drum-only renders by construction
        return "deep_house_groove", None
    if tc == "groove":
        if perc < 0.30:
            bassy = f["low_frac"] > 0.45 and set(item["tags"]) & {"bass", "bassline", "sub", "acid", "303"}
            return ("bassline", None) if bassy else (None, "groove_not_percussive")
        return "deep_house_groove", None
    if tc == "bass":
        if f["low_frac"] < 0.25:
            return None, "bass_without_low_end"
        return "bassline", None
    if tc == "pad":
        if perc > 0.55:
            return None, "pad_too_percussive"
        return "atmos_bass", None
    if tc == "fx":
        t = set(item["tags"])
        if t & {"riser", "sweep", "rise", "uplifter", "build", "buildup"}:
            return "bass_sweep", None
        return "bass_drop", None
    return None, f"unknown_text_cat_{tc}"


def bars_in(n_samples, bpm):
    beats = n_samples / SR * bpm / 60
    return beats / 4


def caption(cat, item, f, bpm, bars, key):
    parts = [CATEGORY_TEXT[cat]]
    if item["source"] == "bassforge_synth":
        parts = [item["name"]] + [w for w in item["tags"] if w not in item["name"]]
    elif item["source"] == "waivops_edm_hse":
        parts.append(", ".join(item["tags"][:5]))
    else:
        extra = [TAG_WORDS[t] for t in item["tags"] if t in TAG_WORDS]
        parts += sorted(set(extra))[:3]
    kind = "oneshot" if item["kind"] == "oneshot" else "loop"
    have = " ".join(parts)
    clash = {"sustained": ("punchy", "hit"), "dense": ("punchy",), "punchy": ("sustained", "pad"), "bright": ("dark",)}
    parts += [w for w in an.character_words(f, kind)
              if w not in have and not any(c in have for c in clash.get(w, ()))]
    if bars:
        parts.append(f"{bars} bars")
    if bpm:
        parts.append(f"{int(round(bpm))} BPM")
    if key:
        parts.append(f"key of {key}" if " " in key else f"tuned to {key}")
    g = genre_of(item)
    if kind == "loop":
        parts.append(f"{g} loop" if g else "electronic loop")
    elif cat in ("bass_drop", "bass_sweep"):
        parts.append("bass fx")
    else:
        parts.append("bass one-shot")
    return ", ".join(p for p in parts if p)


def process(item, out_dir):
    """Returns (record, segments, reject_reason). segments: list of (path, caption, seconds)."""
    try:
        x, sr, info = load(item["path"])
    except Exception as e:  # unreadable file
        return None, [], f"unreadable:{type(e).__name__}"
    rec = {**item, "sha256": sha256(item["path"]), "orig_sr": sr, "orig_subtype": info.subtype,
           "orig_seconds": round(len(x) / sr, 3)}
    if sr < 44100:
        return rec, [], "low_sample_rate"
    if info.subtype in ("PCM_U8", "PCM_S8", "ULAW", "ALAW", "IMA_ADPCM", "MS_ADPCM", "GSM610"):
        return rec, [], "low_bit_depth"
    if len(x) < 0.25 * sr:
        return rec, [], "too_short"
    f = an.features(x, sr)
    rec["features"] = {k: round(float(v), 5) for k, v in f.items()}
    if f["rms_db"] < -50:
        return rec, [], "silent"
    if f["clip_frac"] > 0.001:
        return rec, [], "clipping"
    if an.lossy_lowpass(f):
        return rec, [], "lossy_lowpass_16k"
    perc = an.percussive_ratio(x.mean(1), sr) if item["kind"] == "loop" else 0.0
    rec["perc_ratio"] = round(perc, 3)
    cat, why = decide_category(item, f, perc)
    if cat is None:
        return rec, [], why
    rec["category"] = cat

    segs = []
    if item["kind"] == "loop":
        bpm = item.get("bpm")
        if not bpm:
            if cat != "atmos_bass":
                return rec, [], "no_bpm"
        if bpm:
            bpm = float(bpm)
            nb = bars_in(len(x) / sr * SR, bpm)
            whole = round(nb * 2) / 2  # allow half-bar granularity check
            if nb < 0.95 or abs(nb - round(nb)) > 0.06:
                # not a clean whole-bar loop: keep only whole bars from the start
                if nb < 1:
                    return rec, [], "loop_shorter_than_a_bar"
            nbars = max(1, int(math.floor(nb + 0.06)))
            ratio = 1.0
            if abs(bpm / TARGET_BPM - 1) <= STRETCH_TOL:
                ratio = TARGET_BPM / bpm
            y = to_sr(x, sr, ratio)
            out_bpm = bpm * ratio
            bar_len = int(round(4 * 60 / out_bpm * SR))
            y = y[: nbars * bar_len]
            if len(y) < nbars * bar_len:
                y = np.pad(y, ((0, nbars * bar_len - len(y)), (0, 0)))
            rec.update(out_bpm=round(out_bpm, 2), stretch_ratio=round(ratio, 4), bars=nbars, whole_bars=abs(nb - round(nb)) <= 0.06)
            key = an.detect_key(y.mean(1), SR) if cat in ("bassline", "atmos_bass") else None
            if nbars < LOOP_BARS and LOOP_BARS % nbars == 0 and rec["whole_bars"]:
                chunks = [np.tile(y, (LOOP_BARS // nbars, 1))]
                seg_bars = LOOP_BARS
            elif nbars >= LOOP_BARS:
                n = min(MAX_SEGS_PER_SOURCE, nbars // LOOP_BARS)
                chunks = [y[i * LOOP_BARS * bar_len:(i + 1) * LOOP_BARS * bar_len] for i in range(n)]
                seg_bars = LOOP_BARS
            else:  # e.g. 3 bars, or not a clean loop: keep what we have
                chunks = [y]
                seg_bars = nbars
            for i, c in enumerate(chunks):
                cap = caption(cat, item, an.features(c), out_bpm, seg_bars, key)
                segs.append((c, cap, seg_bars, out_bpm, key))
        else:  # unpulsed pad: up to 3 x 8 s
            y = to_sr(x, sr)
            key = an.detect_key(y.mean(1), SR)
            seglen = int(8 * SR)
            n = max(1, min(MAX_SEGS_PER_SOURCE, len(y) // seglen))
            for i in range(n):
                c = y[i * seglen:(i + 1) * seglen]
                segs.append((c, caption(cat, item, an.features(c), None, None, key), None, None, key))
    else:
        y = trim_tail(to_sr(x, sr))[: int(MAX_ONESHOT_SEC * SR)]
        if len(y) < 0.1 * SR:
            return rec, [], "silent_after_trim"
        key = item.get("key")
        segs.append((y, caption(cat, item, an.features(y), None, None, key), None, None, key))

    written = []
    for i, (c, cap, bars, bpm, key) in enumerate(segs):
        c = normalise(c, item["kind"])
        name = f"{item['source_id']}_{i}" if len(segs) > 1 else item["source_id"]
        if bpm:
            name += f"_{int(round(bpm))}bpm"
        p = out_dir / cat / f"{name}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, c, SR, subtype="PCM_24")
        written.append({"id": name, "path": str(p), "category": cat, "caption": cap,
                        "seconds": round(len(c) / SR, 3), "bars": bars, "bpm": bpm, "key": key,
                        "source_id": item["source_id"], "pack": item["pack"], "kind": item["kind"]})
    return rec, written, None
