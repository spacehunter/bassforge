"""The full Bassforge test-tone set: what gets generated, with names and metadata.

Every file is exact synthesis (see synth.py). `generate_all` writes the WAVs into
group folders plus `index.json`, which the kit packer, the grading page and the tests read.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .. import BPM, SAMPLE_RATE
from ..audio import apply_fades, rms_db, true_peak_db, write_wav
from . import synth as s

SINE_FREQS = [20, 25, 30, 35, 40, 50, 60, 80]
INFRA_FREQS = [10, 15]
TONE_LENGTHS = {"2s": 2.0, "30s": 30.0}
SINE_PEAK_DB = -6.0
SWEEPS = [(20, 200), (10, 120), (20, 20_000), (200, 20), (120, 10)]
SWEEP_LENGTHS = [10, 30]
GROOVE_BARS = [1, 2, 4, 8]
LICENCE = "CC0-1.0 (generated in code by Bassforge)"

# Group -> what it is. Kit categories are mapped in bassforge.kit.categories.
GROUPS = {
    "sines": "Sine tones 20-80 Hz",
    "infra": "Infrasonic sine tones (below 20 Hz)",
    "sweeps": "Log sine sweeps",
    "lfe": "LFE calibration",
    "speaker": "Speaker / sound-system tests",
    "grooves": f"{BPM:g} BPM bass-test grooves",
}


@dataclass
class Tone:
    group: str
    name: str  # file stem, Blackbox-safe
    desc: str
    render: Callable[[], np.ndarray]
    loop: bool = False  # write a whole-file smpl loop
    meta: dict = field(default_factory=dict)  # freq, f1/f2, bars, bpm, fmax, rms_db ...


def _hz(f: float) -> str:
    return f"{f / 1000:g}k" if f >= 1000 else f"{f:g}"


def _sines() -> list[Tone]:
    out = []
    for f in SINE_FREQS + INFRA_FREQS:
        infra = f < 20
        for label, secs in TONE_LENGTHS.items():
            out.append(Tone(
                group="infra" if infra else "sines",
                name=f"{'Infra' if infra else 'Sine'}{f}Hz_{label}",
                desc=(f"{f} Hz sine{' (INFRASONIC: felt, not heard)' if infra else ''}, "
                      f"{secs:g} s, {SINE_PEAK_DB:g} dBFS peak, zero-crossing loop"),
                render=lambda f=f, secs=secs: s.sine(f, secs, SINE_PEAK_DB),
                loop=secs > 2.5,
                meta={"kind": "sine", "freq": f, "seconds": secs, "peak_db": SINE_PEAK_DB,
                      "fmax": f, "infrasonic": infra},
            ))
    return out


def _sweeps() -> list[Tone]:
    out = []
    for f1, f2 in SWEEPS:
        down = f2 < f1
        for secs in SWEEP_LENGTHS:
            name = f"Sweep{'Dn' if down else 'Up'}_{_hz(f1)}-{_hz(f2)}Hz_{secs}s"
            out.append(Tone(
                group="sweeps", name=name,
                desc=f"Log sine sweep {f1:g} Hz -> {f2:g} Hz, {secs} s, -6 dBFS peak",
                render=lambda f1=f1, f2=f2, secs=secs: s.log_sweep(f1, f2, secs, -6.0),
                meta={"kind": "sweep", "f1": f1, "f2": f2, "seconds": secs, "peak_db": -6.0,
                      "fmax": max(f1, f2)},
            ))
    return out


def _lfe() -> list[Tone]:
    def lfe_pink():
        return apply_fades(s.pink_noise(30, 20, 120, rms_db=-20.0, seed=120), 10)

    def lfe_check():
        # 40 Hz, 1 s on / 0.5 s off x 6, peak -10 dBFS: identifies the LFE/sub feed.
        buf = s.silence(9.0)
        burst = s.sine(40, 1.0, -10.0, fade_ms=10)
        for i in range(6):
            s.place(buf, burst, s.n_samples(i * 1.5))
        return buf

    return [
        Tone("lfe", "LFE_Pink20-120_m20dB", "LFE calibration: pink noise band-limited 20-120 Hz "
             "(8th-order Butterworth), -20 dBFS RMS, 30 s, seamless loop", lfe_pink, loop=True,
             meta={"kind": "noise", "lo": 20, "hi": 120, "rms_db": -20.0, "seconds": 30,
                   "fmax": 400}),
        Tone("lfe", "LFE_Check40Hz", "LFE channel check: 40 Hz tone, 1 s on / 0.5 s off x 6, "
             "-10 dBFS peak", lfe_check,
             meta={"kind": "pulses", "freq": 40, "fmax": 40, "peak_db": -10.0}),
    ]


def _chan_id(left: bool, right: bool, count: int) -> np.ndarray:
    """count x 0.3 s 500 Hz bursts in the chosen channel(s), then silence. Mono-free ID."""
    beep = s.sine(500, 0.3, -12.0, fade_ms=10)
    mono = s.silence(0.5 + count * 0.5 + 0.5)
    for i in range(count):
        s.place(mono, beep, s.n_samples(0.5 + i * 0.5))
    return s.stereo(mono if left else 0 * mono, mono if right else 0 * mono)


def _speaker() -> list[Tone]:
    def chan_seq():
        return np.vstack([_chan_id(True, False, 1), _chan_id(False, True, 2),
                          _chan_id(True, True, 3)])

    def phase(kind: str):
        src = s.pink_noise(8.0, 40, 400, rms_db=-20.0, seed=7)
        if kind == "sine":
            src = s.sine(50, 8.0, -10.0, fade_ms=0)
        seg = apply_fades(src, 50)
        gap = s.silence(0.5)
        inn = s.stereo(seg, seg)
        out = s.stereo(seg, -seg)
        if kind == "in":
            return inn
        if kind == "out":
            return out
        z = np.zeros((len(gap), 2))
        return np.vstack([inn, z, out, z, inn, z, out])

    def excursion():
        # Hann bursts (6.5 cycles, CEA-2010 style) stepping 20 -> 60 Hz, each at rising
        # level -24 -> -3 dBFS peak. 0.75 s between bursts. Never above -1 dBTP.
        parts = []
        for f in [20, 25, 30, 35, 40, 50, 60]:
            for lvl in [-24, -18, -12, -6, -3]:
                b = s.hann_burst(f, 6.5, lvl)
                parts += [b, s.silence(0.75)]
            parts.append(s.silence(0.75))
        return np.concatenate([s.silence(0.25)] + parts)

    return [
        Tone("speaker", "Pink_Full_m20dB", "Full-band pink noise 20 Hz-20 kHz, -20 dBFS RMS, "
             "30 s, seamless loop", lambda: apply_fades(s.pink_noise(30, 20, 20_000, -20.0, seed=1), 10),
             loop=True, meta={"kind": "noise", "lo": 20, "hi": 20_000, "rms_db": -20.0,
                              "seconds": 30}),
        Tone("speaker", "ChanID_LRC", "Channel ID (stereo): 1 beep Left, 2 beeps Right, 3 beeps "
             "Centre (both). 500 Hz bursts, no speech", chan_seq,
             meta={"kind": "chanid", "fmax": 500}),
        Tone("speaker", "ChanID_L", "Channel ID: Left only, 1 beep (500 Hz)",
             lambda: _chan_id(True, False, 1), meta={"kind": "chanid", "fmax": 500, "only": "L"}),
        Tone("speaker", "ChanID_R", "Channel ID: Right only, 2 beeps (500 Hz)",
             lambda: _chan_id(False, True, 2), meta={"kind": "chanid", "fmax": 500, "only": "R"}),
        Tone("speaker", "ChanID_C", "Channel ID: Centre (both channels), 3 beeps (500 Hz)",
             lambda: _chan_id(True, True, 3), meta={"kind": "chanid", "fmax": 500, "only": "C"}),
        Tone("speaker", "Phase_InOut_Pink", "Polarity test: 40-400 Hz pink noise, 8 s IN phase, "
             "8 s OUT of phase (R inverted), twice. Out-of-phase sounds thin, bass drops",
             lambda: phase("pink"), meta={"kind": "phase"}),
        Tone("speaker", "Phase_In_Pink", "Polarity: both channels in phase (40-400 Hz pink)",
             lambda: phase("in"), meta={"kind": "phase", "polarity": 1}),
        Tone("speaker", "Phase_Out_Pink", "Polarity: right channel inverted (40-400 Hz pink)",
             lambda: phase("out"), meta={"kind": "phase", "polarity": -1}),
        Tone("speaker", "Phase_InOut_50Hz", "Polarity test with a 50 Hz tone: in / out / in / out, "
             "8 s each. Bass should nearly vanish out of phase", lambda: phase("sine"),
             meta={"kind": "phase", "fmax": 50}),
        Tone("speaker", "Excursion_20-60Hz", "Excursion/burst test: 6.5-cycle Hann bursts at 20, 25, "
             "30, 35, 40, 50, 60 Hz, each at -24/-18/-12/-6/-3 dBFS peak. Stop if the cone bottoms "
             "out", excursion, meta={"kind": "bursts", "fmax": 60}),
        Tone("speaker", "Ref_1kHz_m20dB", "1 kHz reference, -20 dBFS RMS (-16.99 dBFS peak), 10 s",
             lambda: s.sine(1000, 10.0, -20.0 + 20 * np.log10(np.sqrt(2))), loop=True,
             meta={"kind": "sine", "freq": 1000, "seconds": 10, "rms_db": -20.0, "fmax": 1000}),
    ]


def _grooves(bpm: float = BPM) -> list[Tone]:
    beat = 60 / bpm

    def sub_groove(freq: float, bars: int):
        buf = np.zeros(s.loop_length(bars, bpm))
        p = s.sub_pulse(freq, beat * 0.85, -3.0, decay_s=0.3)
        for st in s.beat_starts(bars, bpm):
            s.place(buf, p, st)
        return buf

    def kick_sub(bars: int):
        buf = np.zeros(s.loop_length(bars, bpm))
        k = s.kick(beat * 0.6, peak_db=-4.0)
        b = s.sub_pulse(40, beat * 0.45, -6.0, attack_ms=10, decay_s=0, release_ms=25)
        for i, st in enumerate(s.beat_starts(bars, bpm, per_beat=2)):
            s.place(buf, k if i % 2 == 0 else b, st)
        return buf

    def pump(freq: float, bars: int):
        buf = np.zeros(s.loop_length(bars, bpm))
        n = s.pump_note(freq, beat * 0.97, -3.0)
        for st in s.beat_starts(bars, bpm):
            s.place(buf, n, st)
        return buf

    styles = [
        ("BT_Sub40", "40 Hz sine pulses on every beat", lambda b: sub_groove(40, b), 40),
        ("BT_Sub30", "30 Hz sine pulses on every beat", lambda b: sub_groove(30, b), 30),
        ("BT_KickSub", "Pitch-drop sine kick on the beat + 40 Hz offbeat sub (deep house pattern)",
         kick_sub, 150),
        ("BT_Pump30", "30 Hz sub, sidechain-pump shape on every beat (sustained pressure)",
         lambda b: pump(30, b), 30),
    ]
    out = []
    for stem, desc, fn, fmax in styles:
        for bars in GROOVE_BARS:
            out.append(Tone(
                group="grooves", name=f"{stem}_{bpm:g}bpm_{bars}bar",
                desc=f"{desc}. {bars} bar{'s' if bars > 1 else ''} at exactly {bpm:g} BPM "
                     f"({s.loop_length(bars, bpm)} samples), -3 dBFS peak",
                render=lambda fn=fn, bars=bars: fn(bars), loop=True,
                meta={"kind": "groove", "bpm": bpm, "bars": bars, "fmax": fmax,
                      "samples": s.loop_length(bars, bpm)},
            ))
    return out


def catalog() -> list[Tone]:
    return _sines() + _sweeps() + _lfe() + _speaker() + _grooves()


def generate_all(out_dir: str | Path, only: list[str] | None = None, verbose: bool = False) -> list[dict]:
    """Render every tone to `out_dir/<group>/<name>.wav` and write `out_dir/index.json`."""
    out_dir = Path(out_dir)
    records = []
    for tone in catalog():
        if only and tone.group not in only:
            continue
        x = tone.render()
        rel = Path(tone.group) / f"{tone.name}.wav"
        write_wav(out_dir / rel, x, loop=tone.loop)
        rec = {
            "file": rel.as_posix(), "group": tone.group, "name": tone.name, "desc": tone.desc,
            "channels": 1 if x.ndim == 1 else x.shape[1], "frames": len(x),
            "seconds": round(len(x) / SAMPLE_RATE, 6), "loop": tone.loop,
            "true_peak_db": round(true_peak_db(x), 2), "rms_db": round(rms_db(x), 2),
            "source": "code", "licence": LICENCE, "meta": tone.meta,
        }
        records.append(rec)
        if verbose:
            print(f"  {rel.as_posix():45s} {rec['seconds']:7.2f}s  TP {rec['true_peak_db']:6.2f} dBTP")
    (out_dir / "index.json").write_text(json.dumps(
        {"generator": "bassforge tones", "sample_rate": SAMPLE_RATE, "bit_depth": 24,
         "groups": GROUPS, "files": records}, indent=1))
    return records


__all__ = ["Tone", "catalog", "generate_all", "GROUPS", "LICENCE", "asdict"]
