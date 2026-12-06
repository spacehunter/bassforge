"""Exact signal generators. Pure numpy, deterministic, no model.

All functions return float64 arrays at 48 kHz, mono (n,) or stereo (n, 2).
"""

from __future__ import annotations

import numpy as np

from .. import SAMPLE_RATE as SR
from ..audio import apply_fades, db_to_amp, raised_cosine, remove_dc_shaped


def n_samples(seconds: float) -> int:
    return int(round(seconds * SR))


def sine(freq: float, seconds: float, peak_db: float = -6.0, fade_ms: float = 10.0) -> np.ndarray:
    """Sine starting at phase 0 (a zero crossing).

    The length is rounded to a whole number of cycles, so the last sample before the
    loop point is the sample before a zero crossing: the waveform continues seamlessly
    when the Blackbox loops the file. With integer Hz and whole seconds this is exactly
    `seconds` long.
    """
    cycles = max(1, round(freq * seconds))
    n = int(round(cycles * SR / freq))
    t = np.arange(n) / SR
    x = db_to_amp(peak_db) * np.sin(2 * np.pi * freq * t)
    return apply_fades(x, fade_ms) if fade_ms else x


def log_sweep_phase(f1: float, f2: float, n: int) -> np.ndarray:
    """Phase of an exponential (log) sine sweep f1 -> f2 over n samples (Farina).

    Works for falling sweeps (f2 < f1) too.
    """
    T = n / SR
    t = np.arange(n) / SR
    k = np.log(f2 / f1)
    return 2 * np.pi * f1 * T / k * (np.exp(t * k / T) - 1.0)


def log_sweep_freq(f1: float, f2: float, seconds: float, t: np.ndarray | float) -> np.ndarray:
    """Instantaneous frequency of log_sweep at time t."""
    return f1 * np.exp(np.asarray(t) / seconds * np.log(f2 / f1))


def log_sweep(f1: float, f2: float, seconds: float, peak_db: float = -6.0,
              fade_ms: float = 10.0) -> np.ndarray:
    n = n_samples(seconds)
    x = apply_fades(db_to_amp(peak_db) * np.sin(log_sweep_phase(f1, f2, n)), fade_ms)
    # a sweep's first cycles are long, which leaves a little DC: take it out without
    # touching the zero start/end
    return remove_dc_shaped(x, apply_fades(np.ones(n), fade_ms))


def butter_mag(f: np.ndarray, lo: float | None, hi: float | None, order: int = 8) -> np.ndarray:
    """Magnitude of an order-N Butterworth band-pass (applied in the frequency domain)."""
    g = np.ones_like(f)
    with np.errstate(divide="ignore"):
        if lo:
            g *= 1.0 / np.sqrt(1.0 + (lo / np.maximum(f, 1e-9)) ** (2 * order))
        if hi:
            g *= 1.0 / np.sqrt(1.0 + (f / hi) ** (2 * order))
    return g


def pink_noise(seconds: float, lo: float | None = 20.0, hi: float | None = 20_000.0,
               rms_db: float = -20.0, seed: int = 122, order: int = 8) -> np.ndarray:
    """Band-limited pink noise (-3 dB/octave), built in the frequency domain.

    The noise is circular (periodic over its length), so it loops without a seam. DC is
    exactly zero. Level: RMS in dBFS with 0 dB = full-scale square (plain 20*log10(rms)),
    the usual calibration-noise convention for -20 dBFS pink noise.
    """
    n = n_samples(seconds)
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / SR)
    mag = np.zeros_like(f)
    mag[1:] = 1.0 / np.sqrt(f[1:])
    mag *= butter_mag(f, lo, hi, order)
    mag[0] = 0.0
    spec = mag * np.exp(1j * rng.uniform(0, 2 * np.pi, len(f)))
    if n % 2 == 0:
        spec[-1] = spec[-1].real
    x = np.fft.irfft(spec, n)
    x *= db_to_amp(rms_db) / np.sqrt(np.mean(x ** 2))
    return x


def hann_burst(freq: float, cycles: float = 6.5, peak_db: float = -6.0) -> np.ndarray:
    """Hann-windowed tone burst (CEA-2010 style: 6.5 cycles). Starts and ends at 0."""
    n = int(round(cycles * SR / freq))
    t = np.arange(n) / SR
    w = np.hanning(n)
    return db_to_amp(peak_db) * w * np.sin(2 * np.pi * freq * t)


def gated_tone(freq: float, on_s: float, peak_db: float, fade_ms: float = 10.0) -> np.ndarray:
    return sine(freq, on_s, peak_db, fade_ms)


def silence(seconds: float, channels: int = 1) -> np.ndarray:
    n = n_samples(seconds)
    return np.zeros(n) if channels == 1 else np.zeros((n, channels))


def place(buf: np.ndarray, x: np.ndarray, start: int) -> None:
    """Add x into buf at sample `start` (clipped to buf length)."""
    end = min(len(buf), start + len(x))
    buf[start:end] += x[: end - start]


# --- 122 BPM bar-exact grooves -------------------------------------------------

def bar_samples(bpm: float) -> float:
    """Exact bar length in samples (4/4): 4 * 60 / bpm seconds. Not an integer at 122 BPM."""
    return 4 * 60 * SR / bpm


def loop_length(bars: int, bpm: float) -> int:
    """Loop length in samples: the exact bar length times bars, rounded once.

    At 122 BPM one bar is 94426.23 samples, so 1/2/4/8 bars are 94426/188852/377705/755410
    samples: the rounding error is under half a sample and never accumulates.
    """
    return int(round(bars * bar_samples(bpm)))


def beat_starts(bars: int, bpm: float, per_beat: int = 1) -> list[int]:
    step = 60 * SR / bpm / per_beat
    return [int(round(i * step)) for i in range(bars * 4 * per_beat)]


def sub_pulse(freq: float, seconds: float, peak_db: float, attack_ms: float = 8.0,
              decay_s: float = 0.25, release_ms: float = 20.0) -> np.ndarray:
    """Sine pulse from phase 0: raised-cosine attack, exponential decay, raised-cosine release."""
    n = n_samples(seconds)
    t = np.arange(n) / SR
    env = np.exp(-t / decay_s) if decay_s else np.ones(n)
    na = n_samples(attack_ms / 1000)
    env[:na] *= raised_cosine(na)
    nr = n_samples(release_ms / 1000)
    env[-nr:] *= raised_cosine(nr)[::-1]
    env[-1] = 0.0
    return remove_dc_shaped(db_to_amp(peak_db) * env * np.sin(2 * np.pi * freq * t), env)


def kick(seconds: float, f_end: float = 45.0, f_start: float = 150.0, pitch_tau: float = 0.03,
         decay_s: float = 0.18, peak_db: float = -3.0) -> np.ndarray:
    """Synth kick: sine with exponential pitch drop, phase 0 start, clean release."""
    n = n_samples(seconds)
    t = np.arange(n) / SR
    f = f_end + (f_start - f_end) * np.exp(-t / pitch_tau)
    phase = 2 * np.pi * np.cumsum(f) / SR - 2 * np.pi * f[0] / SR
    env = np.exp(-t / decay_s)
    na = n_samples(0.004)
    env[:na] *= raised_cosine(na)
    nr = n_samples(0.03)
    env[-nr:] *= raised_cosine(nr)[::-1]
    env[-1] = 0.0
    return remove_dc_shaped(db_to_amp(peak_db) * env * np.sin(phase), env)


def pump_note(freq: float, seconds: float, peak_db: float, rise_s: float = 0.15,
              release_ms: float = 15.0) -> np.ndarray:
    """Sidechain-style sub note: silent on the beat, swells up, cut before the next beat."""
    n = n_samples(seconds)
    t = np.arange(n) / SR
    nrise = n_samples(rise_s)
    env = np.ones(n)
    env[:nrise] = raised_cosine(nrise)
    nr = n_samples(release_ms / 1000)
    env[-nr:] *= raised_cosine(nr)[::-1]
    env[-1] = 0.0
    return remove_dc_shaped(db_to_amp(peak_db) * env * np.sin(2 * np.pi * freq * t), env)


def stereo(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    n = max(len(left), len(right))
    out = np.zeros((n, 2))
    out[: len(left), 0] = left
    out[: len(right), 1] = right
    return out
