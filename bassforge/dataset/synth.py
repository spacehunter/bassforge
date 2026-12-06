"""Procedural bass one-shots written for Bassforge (808s, sub hits, drops, sweeps, risers, pressure notes).

These clips are the project's own work, dedicated CC0, and fill categories that have almost no
CC0 recordings (FSL10K is loops only). Every clip is randomised so the LoRA learns the category,
not one patch. Output: float32 stereo at 44.1 kHz, peak <= -1 dBFS.

This is training material only. Test tones for the kit (20/30/40 Hz, sweeps, LFE) are generated
exactly elsewhere and never come from the model.
"""
import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt, sosfilt_zi

SR = 44100
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def note_name(m):
    return f"{NOTES[int(m) % 12]}{int(m) // 12 - 1}"


def phase_from_freq(f):
    return np.cumsum(f / SR) % 1.0


def polyblep_saw(f, phase0=0.0):
    """Band-limited saw for a per-sample frequency curve."""
    dt = f / SR
    ph = (np.cumsum(dt) + phase0) % 1.0
    s = 2 * ph - 1
    m = ph < dt
    t = ph[m] / dt[m]
    s[m] -= t + t - t * t - 1
    m = ph > 1 - dt
    t = (ph[m] - 1) / dt[m]
    s[m] -= t * t + t + t + 1
    return s


def sine(f, phase0=0.0):
    return np.sin(2 * np.pi * (np.cumsum(f / SR) + phase0))


def env_exp(n, attack, decay, sustain=0.0):
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    d = sustain + (1 - sustain) * np.exp(-np.maximum(t - attack, 0) / max(decay, 1e-3))
    return a * d


def tv_lowpass(x, cutoff, res=0.3, stages=2):
    """Modulation-safe lowpass: cascaded TPT state-variable filters (Zavalishin), per-sample cutoff.

    stages=2 gives 24 dB/oct. res in [0, 0.9] adds a resonant peak at the cutoff (first stage only).
    """
    g_all = np.tan(np.pi * np.clip(cutoff, 20, SR * 0.45) / SR)
    y = np.asarray(x, dtype=np.float64)
    for st in range(stages):
        k = 2.0 - 2.0 * (res if st == 0 else 0.0)  # damping: 2 = no resonance... 0 = self-oscillation
        k = max(k, 0.2)
        out = np.empty_like(y)
        s1 = s2 = 0.0
        for i in range(len(y)):
            g = g_all[i]
            hp_ = (y[i] - (k + g) * s1 - s2) / (1 + g * k + g * g)
            bp = g * hp_ + s1
            s1 = g * hp_ + bp
            lp_ = g * bp + s2
            s2 = g * bp + lp_
            out[i] = lp_
        y = out
    return y


def tv_bandpass(x, center, width_oct=0.6, block=256):
    out = np.empty_like(x)
    zi = None
    for i in range(0, len(x), block):
        c = float(np.clip(center[min(i, len(center) - 1)], 40, SR * 0.4))
        lo, hi = c / 2 ** (width_oct / 2), min(c * 2 ** (width_oct / 2), SR * 0.45)
        sos = butter(2, [lo, hi], "band", fs=SR, output="sos")
        if zi is None:
            zi = np.zeros((sos.shape[0], 2))
        out[i:i + block], zi = sosfilt(sos, x[i:i + block], zi=zi)
    return out


def hp(x, fc, order=2):
    return sosfilt(butter(order, fc, "high", fs=SR, output="sos"), x, axis=0)


def lp(x, fc, order=2):
    return sosfilt(butter(order, fc, "low", fs=SR, output="sos"), x, axis=0)


def drive(x, amount):
    return np.tanh(x * amount) / np.tanh(amount)


def reverb(mono, rng, seconds=1.5, mix=0.2, lowcut=200):
    """Cheap stereo reverb: decaying decorrelated noise IR, low end kept dry so the sub stays mono."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-t * 6.9 / seconds)[:, None]
    ir = lp(ir, 6000)
    ir /= np.sqrt((ir ** 2).sum(0))
    wet = np.stack([fftconvolve(mono, ir[:, c])[: len(mono)] for c in range(2)], 1)
    wet = hp(wet, lowcut)
    return mono[:, None] * (1 - mix) + wet * mix * 2.0


def finish(x, peak_db=-1.0, fade=0.01):
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    x = hp(x, 5.0)  # remove DC without shifting the whole clip
    f = int(fade * SR)
    x[-f:] *= np.linspace(1, 0, f)[:, None]
    x[:32] *= np.linspace(0, 1, 32)[:, None]
    p = np.abs(x).max() + 1e-9
    return (x * (10 ** (peak_db / 20) / p)).astype(np.float32)


# ---------------------------------------------------------------- generators
def kick_layer(n, rng, f_end):
    """Transient + body of a kick: pitch sweep ~180->f_end Hz in ~30 ms plus a filtered click."""
    t = np.arange(n) / SR
    f = f_end + (rng.uniform(140, 220) - f_end) * np.exp(-t / rng.uniform(0.012, 0.03))
    body = sine(f) * env_exp(n, 0.0005, rng.uniform(0.05, 0.12))
    click = lp(hp(rng.standard_normal(n), 1500), 9000) * env_exp(n, 0.0002, rng.uniform(0.002, 0.006))
    return body + click * rng.uniform(0.15, 0.45)


def harmonics(x, amount):
    """Saturation that adds 2nd + 3rd harmonics so a sub also reads on small speakers.

    amount 0..1: 0.2 = warm, 1.0 = distorted. Asymmetric term -> 2nd harmonic (DC removed in finish).
    """
    y = x + np.abs(x) * 0.6 * amount
    return drive(y, 1.0 + 7.0 * amount)


def decay_len(decay, cap):
    """Seconds until an exponential decay with time constant `decay` is 60 dB down."""
    return float(min(cap, 0.02 + 6.9 * decay))


def gen_808(rng):
    m = int(rng.integers(28, 41))  # E1..E2
    f0 = midi_hz(m)
    decay = float(rng.uniform(0.25, 0.8))
    dur = decay_len(decay, 6.0)
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f0 * (1 + rng.uniform(0.3, 1.2) * np.exp(-t / rng.uniform(0.02, 0.06)))
    glide = rng.random() < 0.2
    if glide:  # gentle glide down in the tail only
        f *= 2 ** (-rng.uniform(1, 3) / 12 * np.clip((t - 0.3) / max(dur - 0.3, 0.1), 0, 1))
    sat = float(rng.uniform(0.25, 0.9))
    body = harmonics(sine(f), sat) * env_exp(n, 0.001, decay)  # saturate the oscillator: harmonics last the whole tail
    x = body + kick_layer(n, rng, f0 * 2) * rng.uniform(0.4, 0.8)
    words = ["808 bass hit", "tuned", "kick transient"]
    words.append("distorted" if sat > 0.65 else "warm saturation")
    if glide:
        words.append("pitch glide")
    words.append("long tail" if decay > 0.55 else "punchy")
    return finish(x), {"category": "sub_hit", "key": note_name(m), "words": words, "what": "808 bass hit"}


def gen_sub_hit(rng):
    m = int(rng.integers(23, 36))  # B0..B1 (31-62 Hz)
    f0 = midi_hz(m)
    decay = float(rng.uniform(0.3, 0.9))
    dur = decay_len(decay, 6.0)
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f0 * (1 + rng.uniform(0.5, 1.5) * np.exp(-t / rng.uniform(0.02, 0.05)))
    heavy = rng.random() < 0.5
    sat = float(rng.uniform(0.6, 1.0) if heavy else rng.uniform(0.2, 0.45))
    sub = harmonics(sine(f), sat) * env_exp(n, 0.001, decay)
    x = sub + kick_layer(n, rng, f0 * 1.5) * rng.uniform(0.6, 1.0)
    words = ["sub bass hit", "kick and sub", "deep", "low frequency", "powerful" if heavy else "clean", "boom"]
    return finish(x), {"category": "sub_hit", "key": note_name(m), "words": words, "what": "sub bass hit"}


def gen_drop(rng):
    dur = float(rng.uniform(1.5, 5.0))
    n = int(dur * SR)
    t = np.arange(n) / SR
    f_hi, f_lo = rng.uniform(90, 260), rng.uniform(22, 45)
    shape = rng.uniform(1.5, 5)
    f = f_lo + (f_hi - f_lo) * np.exp(-shape * t / dur)
    x = sine(f)
    harm = rng.random() < 0.6
    if harm:
        x += lp(polyblep_saw(f), rng.uniform(300, 1200)) * rng.uniform(0.2, 0.6)
    x *= env_exp(n, 0.002, dur * rng.uniform(0.4, 0.9))
    impact = rng.random() < 0.7
    if impact:
        x += lp(rng.standard_normal(n), 3000) * env_exp(n, 0.001, 0.15) * rng.uniform(0.2, 0.6)
        x += sine(55 * (1 + 3 * np.exp(-t / 0.02))) * env_exp(n, 0.001, 0.4) * 0.8
    x = drive(x, rng.uniform(1, 4))
    x = reverb(x, rng, seconds=rng.uniform(1.0, 3.0), mix=rng.uniform(0.1, 0.35))
    words = ["bass drop", "sub drop", "falling pitch", "deep"]
    words += ["impact"] if impact else []
    words += ["gritty"] if harm else ["clean sub"]
    return finish(x), {"category": "bass_drop", "key": None, "words": words, "what": "bass drop"}


def gen_sweep(rng):
    dur = float(rng.uniform(2.0, 8.0))
    n = int(dur * SR)
    t = np.arange(n) / SR
    m = int(rng.integers(28, 43))
    f0 = midi_hz(m)
    det = rng.uniform(0.1, 0.35)
    f = np.full(n, f0)
    x = polyblep_saw(f) + polyblep_saw(f * 2 ** (det / 12), rng.random()) + 0.8 * sine(f / 2 if f0 > 60 else f)
    up = rng.random() < 0.6
    lo, hi = rng.uniform(80, 200), rng.uniform(1500, 6000)
    p = (t / dur) ** rng.uniform(0.7, 2.0)
    cut = lo * (hi / lo) ** (p if up else 1 - p)
    res = float(rng.uniform(0.2, 0.75))
    x = tv_lowpass(x, cut, res=res)
    x /= np.abs(x).max() + 1e-9
    x *= env_exp(n, rng.uniform(0.01, 0.3), 1e9)
    x = drive(x, rng.uniform(1, 2.5))
    x = reverb(x, rng, seconds=1.5, mix=rng.uniform(0.1, 0.3))
    words = ["bass sweep", "filter sweep", "rising" if up else "falling", "analog saw", "resonant" if res > 0.55 else "warm"]
    rel = int(rng.uniform(0.15, 0.4) * SR)  # release after the reverb: no hard stop
    x[-rel:] *= np.exp(-np.linspace(0, 6.9, rel))[:, None]
    return finish(x), {"category": "bass_sweep", "key": note_name(m), "words": words, "what": "bass filter sweep"}


def gen_riser(rng):
    dur = float(rng.uniform(2.0, 8.0))
    n = int(dur * SR)
    t = np.arange(n) / SR
    p = t / dur
    noise = tv_bandpass(rng.standard_normal(n), 300 * (12000 / 300) ** p, rng.uniform(0.5, 1.5))
    f = rng.uniform(40, 80) * 2 ** (p * rng.uniform(1, 3))
    tone = sine(f) * 0.6 + lp(polyblep_saw(f * 2), 2000) * 0.3
    x = noise * rng.uniform(0.4, 1.0) + tone
    x *= p ** rng.uniform(1.0, 3.0)
    x = reverb(x, rng, seconds=2.0, mix=0.3)
    words = ["riser", "build up", "rising pitch", "sub rumble", "tension"]
    return finish(x, fade=0.005), {"category": "bass_sweep", "key": None, "words": words, "what": "bass riser"}


def gen_pressure(rng):
    """Sustained reese / pressure bass note, the 'pressure / powerful / clean' bass character."""
    dur = float(rng.uniform(2.0, 6.0))
    n = int(dur * SR)
    m = int(rng.integers(26, 40))
    f0 = midi_hz(m)
    f = np.full(n, f0)
    style = rng.choice(["reese", "clean", "pressure"])
    sub = sine(f)
    if style == "clean":
        x = sub + 0.15 * sine(2 * f)
    else:
        det = rng.uniform(0.15, 0.5) if style == "reese" else rng.uniform(0.05, 0.15)
        saws = polyblep_saw(f * 2 ** (-det / 12)) + polyblep_saw(f * 2 ** (det / 12), 0.37)
        lfo = 1 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.1, 2) * np.arange(n) / SR)
        x = sub + tv_lowpass(saws, rng.uniform(250, 900) * lfo, res=0.2) * rng.uniform(0.3, 0.7)
        x /= np.abs(x).max() + 1e-9
        x = drive(x, rng.uniform(1.5, 4))
    x *= env_exp(n, rng.uniform(0.005, 0.2), dur * 0.3, sustain=rng.uniform(0.6, 0.95))
    rel = int(rng.uniform(0.15, 0.5) * SR)  # release tail instead of a hard stop
    x[-rel:] *= np.exp(-np.linspace(0, 6.9, rel))
    words = {"reese": ["reese bass", "pressure", "wide", "growling"],
             "clean": ["clean sub bass", "pure", "deep", "round"],
             "pressure": ["pressure bass", "powerful", "saturated", "dense"]}[style]
    return finish(x), {"category": "bass_pressure", "key": note_name(m), "words": list(words), "what": "sustained bass note"}


GENERATORS = {
    "808": gen_808, "sub_hit": gen_sub_hit, "drop": gen_drop,
    "sweep": gen_sweep, "riser": gen_riser, "pressure": gen_pressure,
}
