"""CPU audio analysis for curation: quality gates, bass/percussion features, key, caption words.

Nothing here judges musical quality: these are gates for obvious defects (clipping, low sample
rate, lossy transcodes, silence) plus descriptors used to write captions. Joe judges by ear.
"""
import numpy as np

SR = 44100

KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def band_energy(mono, sr, lo, hi, spec=None, freqs=None):
    if spec is None:
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
        freqs = np.fft.rfftfreq(len(mono), 1 / sr)
    m = (freqs >= lo) & (freqs < hi)
    return float(spec[m].sum())


def clip_fraction(x, thresh=0.9995, run=3):
    """Fraction of samples inside runs of >= `run` consecutive near-full-scale samples."""
    hot = (np.abs(x) >= thresh).any(axis=1) if x.ndim == 2 else np.abs(x) >= thresh
    if not hot.any():
        return 0.0
    d = np.diff(np.concatenate([[0], hot.astype(np.int8), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    lens = ends - starts
    return float(lens[lens >= run].sum()) / len(hot)


def spectral_profile(mono, sr):
    """Average power spectrum over 8192-sample frames (enough resolution for 20-60 Hz bands)."""
    n = 8192
    if len(mono) < n:
        mono = np.pad(mono, (0, n - len(mono)))
    hop = n // 2
    frames = np.lib.stride_tricks.sliding_window_view(mono, n)[::hop]
    frames = frames[:400]
    spec = (np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2).mean(0)
    return spec, np.fft.rfftfreq(n, 1 / sr)


def features(x, sr=SR):
    """x: float (n, 2). Returns a dict of descriptors."""
    mono = x.mean(1)
    side = (x[:, 0] - x[:, 1]) / 2
    spec, freqs = spectral_profile(mono, sr)
    tot = spec.sum() + 1e-20

    def frac(lo, hi):
        return band_energy(None, sr, lo, hi, spec, freqs) / tot

    rms = float(np.sqrt((mono ** 2).mean()) + 1e-12)
    peak = float(np.abs(x).max() + 1e-12)
    centroid = float((spec * freqs).sum() / tot)
    e_12_15 = frac(12000, 15000)
    e_16_19 = frac(16000, 19500)
    return {
        "rms_db": 20 * np.log10(rms),
        "peak_db": 20 * np.log10(peak),
        "crest_db": 20 * np.log10(peak / rms),
        "sub_frac": frac(20, 60),          # true sub
        "low_frac": frac(20, 150),         # bass region
        "infra_frac": frac(5, 25),
        "centroid": centroid,
        "width": float(np.sqrt((side ** 2).mean()) / (np.sqrt((mono ** 2).mean()) + 1e-12)),
        "hf_12_15": e_12_15,
        "hf_16_19": e_16_19,
        "clip_frac": clip_fraction(x),
    }


def lossy_lowpass(f):
    """True when content up to 15 kHz exists but stops dead at ~16 kHz (typical MP3 transcode)."""
    return f["hf_12_15"] > 1e-5 and f["hf_16_19"] < f["hf_12_15"] * 1e-4


def percussive_ratio(mono, sr):
    import librosa
    y = librosa.resample(mono, orig_sr=sr, target_sr=22050) if sr != 22050 else mono
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    H, P = librosa.decompose.hpss(S)
    return float((P ** 2).sum() / ((H ** 2).sum() + (P ** 2).sum() + 1e-12))


def detect_key(mono, sr, min_margin=0.08):
    """Krumhansl-Schmuckler on CQT chroma. Returns 'A minor' style or None if not confident."""
    import librosa
    y = librosa.resample(mono, orig_sr=sr, target_sr=22050)
    if len(y) < 22050:
        return None
    chroma = librosa.feature.chroma_cqt(y=y, sr=22050, fmin=librosa.note_to_hz("C1"), n_octaves=6).mean(1)
    if chroma.sum() <= 0:
        return None
    scores = []
    for i in range(12):
        scores.append((np.corrcoef(np.roll(KS_MAJOR, i), chroma)[0, 1], f"{NOTES[i]} major"))
        scores.append((np.corrcoef(np.roll(KS_MINOR, i), chroma)[0, 1], f"{NOTES[i]} minor"))
    scores.sort(reverse=True)
    if scores[0][0] < 0.6 or scores[0][0] - scores[1][0] < min_margin:
        return None
    return scores[0][1]


def estimate_tempo(mono, sr):
    import librosa
    y = librosa.resample(mono, orig_sr=sr, target_sr=22050)
    t, _ = librosa.beat.beat_track(y=y, sr=22050)
    return float(np.atleast_1d(t)[0])


def character_words(f, kind):
    """Plain caption descriptors from features. kind: 'loop' | 'oneshot'."""
    w = []
    if f["sub_frac"] > 0.35:
        w.append("sub-heavy")
    elif f["low_frac"] > 0.55:
        w.append("deep")
    if f["centroid"] < 350:
        w.append("dark")
    elif f["centroid"] < 1200:
        w.append("warm")
    elif f["centroid"] > 3500:
        w.append("bright")
    if f["crest_db"] > 18:
        w.append("punchy")
    elif f["crest_db"] < 10:
        w.append("dense" if kind == "loop" else "sustained")
    if f["width"] > 0.35:
        w.append("wide stereo")
    elif f["width"] < 0.03:
        w.append("mono")
    return w
