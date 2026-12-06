"""Exactness checks for every generated test tone."""

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

from bassforge.audio import apply_fades, read_smpl_loop, true_peak_db
from bassforge.tones import catalog
from bassforge.tones.synth import bar_samples, log_sweep_freq, loop_length

SR = 48_000


def load(tones_dir, rec):
    x, sr = sf.read(tones_dir / rec["file"], dtype="float64", always_2d=True)
    return x, sr


def fft_peak_hz(x: np.ndarray, sr: int = SR) -> float:
    """Peak frequency with a Hann window, zero-padded to <= 0.006 Hz bins + parabolic fit."""
    n = 1 << 23
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    k = int(np.argmax(spec[1:])) + 1
    a, b, c = np.log(spec[k - 1:k + 2] + 1e-30)
    delta = 0.5 * (a - c) / (a - 2 * b + c)
    return (k + delta) * sr / n


def test_catalog_complete(index):
    names = {r["name"] for r in index}
    for f in [20, 25, 30, 35, 40, 50, 60, 80]:
        assert {f"Sine{f}Hz_2s", f"Sine{f}Hz_30s"} <= names
    for f in [10, 15]:
        assert {f"Infra{f}Hz_2s", f"Infra{f}Hz_30s"} <= names
    for s in ["SweepUp_20-200Hz", "SweepUp_10-120Hz", "SweepUp_20-20kHz", "SweepDn_200-20Hz",
              "SweepDn_120-10Hz"]:
        assert {f"{s}_10s", f"{s}_30s"} <= names
    assert {"LFE_Pink20-120_m20dB", "LFE_Check40Hz", "Pink_Full_m20dB", "ChanID_LRC",
            "Phase_InOut_Pink", "Excursion_20-60Hz", "Ref_1kHz_m20dB"} <= names
    for bars in [1, 2, 4, 8]:
        assert f"BT_Sub40_122bpm_{bars}bar" in names
    assert len(index) == len(catalog())


def test_all_infra_labelled(index):
    for r in index:
        f = r["meta"].get("freq")
        if f is not None and f < 20:
            assert r["group"] == "infra" and r["name"].startswith("Infra")
            assert "INFRASONIC" in r["desc"]


def test_format_48k_24bit(tones_dir, index):
    for r in index:
        info = sf.info(tones_dir / r["file"])
        assert info.samplerate == SR, r["file"]
        assert info.subtype == "PCM_24", r["file"]
        assert info.format == "WAV", r["file"]
        assert info.channels in (1, 2), r["file"]


def test_names_blackbox_safe(index):
    import re
    for r in index:
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,40}", r["name"]), r["name"]


def test_true_peak_headroom(tones_dir, index):
    for r in index:
        x, _ = load(tones_dir, r)
        assert true_peak_db(x) <= -1.0, r["file"]
        assert np.max(np.abs(x)) <= 10 ** (-1 / 20), r["file"]


def test_no_dc(tones_dir, index):
    for r in index:
        x, _ = load(tones_dir, r)
        assert np.all(np.abs(x.mean(axis=0)) < 1e-4), r["file"]


def test_starts_and_ends_at_zero(tones_dir, index):
    """No click when a pad triggers or stops: first and last samples at (24-bit) zero."""
    for r in index:
        x, _ = load(tones_dir, r)
        assert np.max(np.abs(x[0])) < 1e-6, r["file"]
        assert np.max(np.abs(x[-1])) < 1e-6, r["file"]


SOS_HP = butter(8, 2000, "highpass", fs=SR, output="sos")


def hf_peak_db(y: np.ndarray) -> float:
    """Peak level above 2 kHz. Clicks are broadband, bass material has nothing up there."""
    return 20 * np.log10(np.max(np.abs(sosfilt(SOS_HP, y, axis=0))) + 1e-15)


def test_click_detector_catches_small_clicks():
    t = np.arange(SR) / SR
    x = apply_fades(0.5 * np.sin(2 * np.pi * 40 * t), 10)
    assert hf_peak_db(x[:, None]) < -90
    x[SR // 2:] += 0.002  # a 0.2 % step (-54 dBFS): a faint click
    assert hf_peak_db(x[:, None]) > -70


def test_no_clicks_in_bass_material(tones_dir, index):
    """Bass-only files (content <= 200 Hz) have nothing above 2 kHz, also across the loop
    seam (looping files are played twice back to back). Grooves allow -80 dBFS: the pulse
    and kick onsets are shaped (4-10 ms raised cosine) but are onsets by design."""
    checked = 0
    for r in index:
        fmax = r["meta"].get("fmax")
        if fmax is None or fmax > 200:
            continue
        x, _ = load(tones_dir, r)
        y = np.vstack([x, x]) if r["loop"] else x
        limit = -80 if r["group"] == "grooves" else -90
        peak = hf_peak_db(y)
        assert peak < limit, f"{r['file']}: {peak:.1f} dBFS above 2 kHz"
        checked += 1
    assert checked >= 40


def test_sine_frequency_exact(tones_dir, index):
    for r in index:
        if r["meta"].get("kind") != "sine":
            continue
        x, _ = load(tones_dir, r)
        f = fft_peak_hz(x[:, 0])
        assert abs(f - r["meta"]["freq"]) < 0.1, f"{r['file']}: {f:.4f} Hz"


def test_sine_lengths_and_whole_cycles(tones_dir, index):
    for r in index:
        m = r["meta"]
        if m.get("kind") != "sine":
            continue
        x, _ = load(tones_dir, r)
        assert len(x) == round(m["seconds"] * SR), r["file"]
        assert (len(x) * m["freq"]) % SR == 0, f"{r['file']}: not a whole number of cycles"


def test_sustained_tones_have_loop_points(tones_dir, index):
    for r in index:
        if r["loop"]:
            x, _ = load(tones_dir, r)
            assert read_smpl_loop(tones_dir / r["file"]) == (0, len(x) - 1), r["file"]


def test_sweep_instantaneous_frequency(tones_dir, index):
    """Log sweep: the dominant frequency in a 0.5 s window matches the formula within 2%."""
    for r in index:
        m = r["meta"]
        if m.get("kind") != "sweep":
            continue
        x, _ = load(tones_dir, r)
        T = m["seconds"]
        for frac in (0.25, 0.5, 0.75):
            t0 = frac * T
            w = int(0.5 * SR)
            seg = x[int(t0 * SR) - w // 2:int(t0 * SR) + w // 2, 0]
            f_meas = fft_peak_hz(seg)
            f_exp = float(log_sweep_freq(m["f1"], m["f2"], T, t0))
            assert abs(f_meas - f_exp) / f_exp < 0.02, f"{r['file']} @ {t0}s: {f_meas:.2f} vs {f_exp:.2f}"


def test_noise_rms_and_band(tones_dir, index):
    for r in index:
        m = r["meta"]
        if m.get("kind") != "noise":
            continue
        x, _ = load(tones_dir, r)
        body = x[SR:-SR, 0]  # skip the fades
        rms = 20 * np.log10(np.sqrt(np.mean(body ** 2)))
        assert abs(rms - m["rms_db"]) < 0.25, f"{r['file']}: {rms:.2f} dBFS RMS"
        spec = np.abs(np.fft.rfft(x[:, 0])) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        inband = spec[(f >= m["lo"] * 0.8) & (f <= m["hi"] * 1.25)].sum() / spec.sum()
        assert inband > 0.98, f"{r['file']}: {inband:.3f} in band"


def test_bar_loops_sample_exact(tones_dir, index):
    assert loop_length(1, 122) == 94426 and loop_length(8, 122) == 755410
    loops = [r for r in index if r["meta"].get("kind") == "groove"]
    assert len(loops) >= 16
    for r in loops:
        m = r["meta"]
        x, _ = load(tones_dir, r)
        exact = m["bars"] * bar_samples(m["bpm"])
        assert len(x) == round(exact), r["file"]
        assert abs(len(x) - exact) <= 0.5
        assert f"_{m['bpm']:g}bpm_{m['bars']}bar" in r["name"]


def test_groove_pulses_on_the_beat(tones_dir, index):
    """Energy onsets fall on exact 122 BPM beat positions (within 2 ms)."""
    r = next(r for r in index if r["name"] == "BT_Sub40_122bpm_4bar")
    x, _ = load(tones_dir, r)
    env = np.abs(x[:, 0])
    beat = 60 * SR / 122
    for i in range(16):
        st = int(round(i * beat))
        seg = env[st: st + int(0.05 * SR)]
        assert seg.max() > 0.3
        before = env[max(0, st - int(0.02 * SR)): st]
        assert before.size == 0 or before.max() < 1e-3, f"beat {i}: sound before the beat"


def test_stereo_tests(tones_dir, index):
    by = {r["name"]: r for r in index}
    x, _ = load(tones_dir, by["ChanID_L"]); assert x[:, 1].max() == 0 and x[:, 0].max() > 0.1
    x, _ = load(tones_dir, by["ChanID_R"]); assert x[:, 0].max() == 0 and x[:, 1].max() > 0.1
    x, _ = load(tones_dir, by["ChanID_C"]); assert np.allclose(x[:, 0], x[:, 1])
    x, _ = load(tones_dir, by["Phase_In_Pink"]); assert np.allclose(x[:, 0], x[:, 1])
    x, _ = load(tones_dir, by["Phase_Out_Pink"]); assert np.allclose(x[:, 0], -x[:, 1], atol=2.5e-7)  # 1 LSB of 24-bit


def test_excursion_levels_rise_and_stay_safe(tones_dir, index):
    r = next(r for r in index if r["name"] == "Excursion_20-60Hz")
    x, _ = load(tones_dir, r)
    assert -4 < true_peak_db(x) <= -1.0
