"""Shared audio helpers: WAV I/O (48 kHz / 24-bit), true peak, fades, loop chunks."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import SAMPLE_RATE, SUBTYPE

TRUE_PEAK_CEILING_DB = -1.0  # hard ceiling for everything we write
OVERSAMPLE = 4  # ITU-R BS.1770-style 4x oversampled true-peak estimate


def db_to_amp(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def amp_to_db(amp: float) -> float:
    return float(20.0 * np.log10(max(amp, 1e-12)))


def as_2d(x: np.ndarray) -> np.ndarray:
    """Return audio as (frames, channels)."""
    return x[:, None] if x.ndim == 1 else x


def true_peak(x: np.ndarray, oversample: int = OVERSAMPLE) -> float:
    """Linear true peak: max |x| after polyphase oversampling (per channel)."""
    x2 = as_2d(np.asarray(x, dtype=np.float64))
    # Pad so the polyphase filter sees silence at both ends, like a player would.
    pad = np.zeros((64, x2.shape[1]))
    up = resample_poly(np.vstack([pad, x2, pad]), oversample, 1, axis=0)
    return float(max(np.max(np.abs(up)), np.max(np.abs(x2))))


def true_peak_db(x: np.ndarray) -> float:
    return amp_to_db(true_peak(x))


def rms_db(x: np.ndarray) -> float:
    """RMS level in dBFS, 0 dB = full-scale square wave (AES17 would read +3.01 dB for sines)."""
    return amp_to_db(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))))


def raised_cosine(n: int) -> np.ndarray:
    """Rising half-Hann ramp of n samples, 0 -> 1 (first sample exactly 0)."""
    if n <= 0:
        return np.ones(0)
    return 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)


def apply_fades(x: np.ndarray, fade_in_ms: float = 10.0, fade_out_ms: float | None = None,
                sr: int = SAMPLE_RATE) -> np.ndarray:
    """Raised-cosine fade in/out. The last sample ends at exactly 0."""
    fade_out_ms = fade_in_ms if fade_out_ms is None else fade_out_ms
    y = np.array(x, dtype=np.float64, copy=True)
    y2 = as_2d(y)
    n_in = min(int(round(sr * fade_in_ms / 1000)), len(y2) // 2)
    n_out = min(int(round(sr * fade_out_ms / 1000)), len(y2) // 2)
    if n_in:
        y2[:n_in] *= raised_cosine(n_in)[:, None]
    if n_out:
        # mirror of the fade-in, but shifted so the final sample is exactly zero
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(n_out, 0, -1) - 1) / max(n_out - 1, 1))
        y2[-n_out:] *= ramp[:, None]
    return y


def remove_dc(x: np.ndarray) -> np.ndarray:
    x2 = as_2d(np.asarray(x, dtype=np.float64))
    out = x2 - x2.mean(axis=0, keepdims=True)
    return out[:, 0] if np.asarray(x).ndim == 1 else out


class HeadroomError(ValueError):
    pass


def check_headroom(x: np.ndarray, ceiling_db: float = TRUE_PEAK_CEILING_DB) -> float:
    tp = true_peak_db(x)
    if tp > ceiling_db:
        raise HeadroomError(f"true peak {tp:.2f} dBTP exceeds {ceiling_db} dBTP")
    return tp


def limit_to_ceiling(x: np.ndarray, ceiling_db: float = TRUE_PEAK_CEILING_DB - 0.05) -> np.ndarray:
    """Scale down (never up) so the true peak sits at or under the ceiling."""
    tp = true_peak(x)
    lim = db_to_amp(ceiling_db)
    return x * (lim / tp) if tp > lim else x


def smpl_chunk(n_frames: int, sr: int = SAMPLE_RATE, loop: bool = True, unity_note: int = 60) -> bytes:
    """RIFF 'smpl' chunk: root note + one forward loop over the whole file.

    The Blackbox 3.0 manual (p. 32) says LpStr/LpEnd and the root note are read from
    the WAV file when a sample is loaded. MIDI unity note 60 = Blackbox's default
    (middle C), so triggering C on the Hapax plays the tone at its exact frequency.
    """
    loops = [(0, 0, 0, n_frames - 1, 0, 0)] if loop else []
    body = struct.pack("<9I", 0, 0, int(round(1e9 / sr)), unity_note, 0, 0, 0, len(loops), 0)
    for lp in loops:
        body += struct.pack("<6I", *lp)
    return b"smpl" + struct.pack("<I", len(body)) + body


def _append_chunk(path: Path, chunk: bytes) -> None:
    data = bytearray(path.read_bytes())
    if len(data) % 2:
        data += b"\x00"
    data += chunk
    if len(chunk) % 2:
        data += b"\x00"
    struct.pack_into("<I", data, 4, len(data) - 8)
    path.write_bytes(bytes(data))


def write_wav(path: str | Path, x: np.ndarray, sr: int = SAMPLE_RATE, loop: bool = False,
              check: bool = True) -> Path:
    """Write 48 kHz / 24-bit PCM WAV. Refuses anything over -1 dBTP when check=True."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] not in (1, 2):
        raise ValueError("Blackbox takes 1 or 2 channel WAVs")
    if check:
        check_headroom(x)
    sf.write(path, x, sr, subtype=SUBTYPE, format="WAV")
    _append_chunk(path, smpl_chunk(len(x), sr, loop=loop))
    return path


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float64", always_2d=False)
    return x, sr


def read_smpl_loop(path: str | Path) -> tuple[int, int] | None:
    """Return (start, end) of the first smpl loop, or None."""
    data = Path(path).read_bytes()
    pos = 12
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        if cid == b"smpl":
            n_loops = struct.unpack_from("<I", data, pos + 8 + 28)[0]
            if n_loops:
                _, _, start, end, _, _ = struct.unpack_from("<6I", data, pos + 8 + 36)
                return start, end
            return None
        pos += 8 + size + (size % 2)
    return None


def to_48k(x: np.ndarray, sr: int) -> np.ndarray:
    """Resample any rate to 48 kHz (polyphase, exact rational ratio)."""
    if sr == SAMPLE_RATE:
        return x
    from math import gcd
    g = gcd(SAMPLE_RATE, sr)
    return resample_poly(x, SAMPLE_RATE // g, sr // g, axis=0)


def remove_dc_shaped(x: np.ndarray, env: np.ndarray) -> np.ndarray:
    """Remove DC by subtracting a scaled copy of `env` (an envelope that is 0 at the ends).

    Unlike subtracting the mean, this keeps silent edges at exactly zero, so a pulse or a
    faded sweep still starts and ends on 0 and has zero mean.
    """
    x = np.asarray(x, dtype=np.float64)
    k = x.sum(axis=0) / env.sum()
    return x - (env[:, None] * k if x.ndim == 2 else env * k)
