"""Build a Blackbox-ready kit: category folders, safe names, manifest.csv, zip.

Blackbox 3.0 user manual (1010music, 2023), pp. 59-60:
  * WAV, 1 or 2 channels, 16/24/32-bit, any rate, "48kHz is the preferred sample rate".
  * Names may use A-Z, 0-9 and some special characters; NOT allowed: " / \\ ? * < > : |
  * "File names must be less than 256 characters, including the path name."
  * Folders and sub-folders are supported ("You can create your own folder structure").
We go stricter: 48 kHz/24-bit only, names [A-Za-z0-9_-] at most MAX_STEM chars, one
folder level under the kit root, full SD path well under 256 characters.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import BPM, SAMPLE_RATE
from ..audio import apply_fades, limit_to_ceiling, read_smpl_loop, to_48k, write_wav
from ..tones.synth import bar_samples, loop_length
from .categories import CATEGORIES, LOOP_CATEGORIES, TONE_GROUP_TO_CATEGORY, category_for_folder

MAX_STEM = 40  # characters before ".wav"
MAX_SD_PATH = 120  # our own cap, manual limit is < 256 incl. path
AUDIO_EXT = {".wav", ".flac", ".aif", ".aiff", ".ogg"}
DEFAULT_MODEL_LICENCE = "UNSET - fill in the model + training-data licence"


@dataclass
class KitEntry:
    file: str  # path inside the kit root, posix
    category: str  # folder name
    source: str  # code | model
    licence: str
    seconds: float
    channels: int
    origin: str  # where it came from
    desc: str = ""
    section: str = ""  # grading-page section (e.g. "Extreme bass" inside 04_Bass_Pressure)
    variant: str = ""  # model clips: "LoRA bf_run1 step3500", "BASE (no LoRA)", ...


def safe_stem(name: str, max_len: int = MAX_STEM) -> str:
    """ASCII, no spaces, only [A-Za-z0-9_-], trimmed to max_len."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_-") or "clip"
    return s[:max_len].rstrip("_-")


def _unique(stem: str, taken: set[str]) -> str:
    if stem.lower() not in taken:
        taken.add(stem.lower())
        return stem
    for i in range(2, 1000):
        cand = f"{stem[: MAX_STEM - 3]}_{i:02d}"
        if cand.lower() not in taken:
            taken.add(cand.lower())
            return cand
    raise RuntimeError(f"too many clips named {stem}")


def fit_to_bars(x: np.ndarray, bpm: float = BPM) -> tuple[np.ndarray, int]:
    """Cut a loop to the largest whole number of bars (1, 2, 4, 8, ...) at bpm, sample-exact.

    Pads with silence if the clip is a hair short of a bar (< 1%). Returns (audio, bars).
    """
    bar = bar_samples(bpm)
    bars = int(np.floor(len(x) / bar + 0.01))
    if bars < 1:
        raise ValueError(f"loop shorter than one bar at {bpm:g} BPM")
    # prefer power-of-two bar counts, which is what Hapax patterns use
    bars = 2 ** int(np.floor(np.log2(bars)))
    n = loop_length(bars, bpm)
    if len(x) >= n:
        y = x[:n]
    else:
        pad = np.zeros((n - len(x),) + x.shape[1:])
        y = np.concatenate([x, pad])
    return apply_fades(y, 2.0, 2.0), bars


def loop_name(stem: str, bpm: float, bars: int) -> str:
    stem = re.sub(r"_?\d+(\.\d+)?bpm", "", stem, flags=re.I)
    stem = re.sub(r"_?\d+bars?", "", stem, flags=re.I)
    tail = f"_{bpm:g}bpm_{bars}bar"
    return safe_stem(stem, MAX_STEM - len(tail)) + tail


def _read_model_meta(folder: Path) -> dict[str, dict[str, str]]:
    """Optional per-clip metadata: a manifest.csv/sources.csv with a file column and any of
    licence, description, section, variant."""
    out: dict[str, dict[str, str]] = {}
    for name in ("manifest.csv", "sources.csv"):
        p = folder / name
        if p.exists():
            with p.open(newline="") as fh:
                for row in csv.DictReader(fh):
                    f = row.get("file") or row.get("filename")
                    if not f:
                        continue
                    meta = {"licence": row.get("licence") or row.get("license") or "",
                            "desc": row.get("description") or row.get("desc") or "",
                            "section": row.get("section") or "", "variant": row.get("variant") or ""}
                    out[Path(f).name] = {k: v for k, v in meta.items() if v}
    return out


def _read_model_licences(folder: Path) -> dict[str, str]:
    """file name -> licence (kept for callers of the PR #1 API)."""
    return {f: m["licence"] for f, m in _read_model_meta(folder).items() if "licence" in m}


def build_kit(out_dir: str | Path, tones_dir: str | Path | None = None,
              model_dirs: list[str | Path] | None = None, kit_name: str = "Bassforge",
              model_licence: str = DEFAULT_MODEL_LICENCE, bpm: float = BPM,
              zip_parts_mb: float | None = None, clean: bool = True) -> dict:
    """Assemble the kit at out_dir/<kit_name>/ and zip it. Returns a summary dict."""
    out_dir = Path(out_dir)
    root = out_dir / kit_name
    if clean and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    taken: dict[str, set[str]] = {}
    entries: list[KitEntry] = []
    warnings: list[str] = []

    def add(rel_cat: str, stem: str) -> Path:
        folder = CATEGORIES[rel_cat][0]
        stem = _unique(stem, taken.setdefault(folder, set()))
        rel = Path(folder) / f"{stem}.wav"
        sd_path = f"/{kit_name}/{rel.as_posix()}"
        if len(sd_path) > MAX_SD_PATH:
            raise ValueError(f"SD path too long ({len(sd_path)}): {sd_path}")
        return rel

    # 1. code-generated tones (already 48k/24-bit, already checked) are copied verbatim
    if tones_dir:
        tones_dir = Path(tones_dir)
        index = json.loads((tones_dir / "index.json").read_text())
        for rec in index["files"]:
            cat = TONE_GROUP_TO_CATEGORY[rec["group"]]
            rel = add(cat, safe_stem(rec["name"]))
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tones_dir / rec["file"], root / rel)
            entries.append(KitEntry(rel.as_posix(), CATEGORIES[cat][0], "code", rec["licence"],
                                    rec["seconds"], rec["channels"], rec["file"], rec["desc"]))

    # 2. model output: <dir>/<category folder>/*.wav, converted to 48k/24-bit
    for mdir in model_dirs or []:
        mdir = Path(mdir)
        meta_map = _read_model_meta(mdir)
        for sub in sorted(p for p in mdir.iterdir() if p.is_dir()):
            cat = category_for_folder(sub.name)
            if cat is None:
                warnings.append(f"skipped folder {sub} (no matching category)")
                continue
            for f in sorted(p for p in sub.rglob("*") if p.suffix.lower() in AUDIO_EXT):
                x, sr = sf.read(f, dtype="float64", always_2d=False)
                if x.ndim == 2 and x.shape[1] > 2:
                    warnings.append(f"skipped {f}: {x.shape[1]} channels (Blackbox takes 1-2)")
                    continue
                x = to_48k(x, sr)
                stem = safe_stem(f.stem)
                prefix = CATEGORIES[cat][1]
                if not stem.lower().startswith(prefix.lower()):
                    stem = safe_stem(f"{prefix}_{stem}")
                is_loop = cat in LOOP_CATEGORIES
                if is_loop:
                    try:
                        x, bars = fit_to_bars(x, bpm)
                    except ValueError as e:
                        warnings.append(f"skipped {f}: {e}")
                        continue
                    stem = loop_name(stem, bpm, bars)
                else:
                    x = apply_fades(x, 1.0, 5.0)  # click-safe ends
                x = x - np.mean(x, axis=0)  # DC
                x = limit_to_ceiling(x)
                rel = add(cat, stem)
                write_wav(root / rel, x, loop=is_loop)
                meta = meta_map.get(f.name, {})
                entries.append(KitEntry(rel.as_posix(), CATEGORIES[cat][0], "model",
                                        meta.get("licence", model_licence),
                                        round(len(x) / SAMPLE_RATE, 6),
                                        1 if x.ndim == 1 else x.shape[1], str(f),
                                        meta.get("desc", ""), meta.get("section", ""),
                                        meta.get("variant", "")))

    if not entries:
        raise ValueError("kit is empty: pass --tones and/or --model")

    entries.sort(key=lambda e: e.file)
    with (root / "manifest.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "category", "source", "licence", "seconds", "channels", "description",
                    "origin", "section", "variant"])
        for e in entries:
            w.writerow([e.file, e.category, e.source, e.licence, f"{e.seconds:.3f}", e.channels,
                        e.desc, e.origin, e.section, e.variant])
    (root / "README.txt").write_text(_kit_readme(kit_name, entries, bpm))
    zips = zip_kit(root, out_dir, kit_name, zip_parts_mb)
    return {"root": str(root), "files": len(entries), "zips": [str(z) for z in zips],
            "warnings": warnings, "entries": entries}


def _kit_readme(kit_name: str, entries: list[KitEntry], bpm: float) -> str:
    cats = sorted({e.category for e in entries})
    lines = [
        f"{kit_name} - Bassforge kit for the 1010music Blackbox",
        "",
        f"Copy the folder '{kit_name}' to the root of the Blackbox microSD card, then load",
        "files from the pad's WAV screen. All WAVs are 48 kHz / 24-bit, peaks <= -1 dBTP.",
        f"Loops are whole bars at exactly {bpm:g} BPM; their loop points are in the file.",
        "",
        "WARNING: test tones and infrasonic files can damage speakers and hearing at high",
        "level. Start with the volume low. Infra* files are below 20 Hz: felt, not heard.",
        "",
        "Folders:",
    ] + [f"  {c}  ({sum(e.category == c for e in entries)} files)" for c in cats] + [
        "",
        "manifest.csv lists every file with its source (code/model) and licence.",
    ]
    return "\n".join(lines) + "\n"


def zip_kit(root: Path, out_dir: Path, kit_name: str, parts_mb: float | None = None) -> list[Path]:
    """Zip the kit with `kit_name/` as the top folder.

    With parts_mb, write several standalone zips (each under parts_mb) that all unpack into
    the same tree; part 1 carries manifest.csv and README.txt.
    """
    files = sorted(p for p in root.rglob("*") if p.is_file())
    meta = [p for p in files if p.suffix != ".wav"]
    wavs = [p for p in files if p.suffix == ".wav"]
    if not parts_mb:
        z = out_dir / f"{kit_name}.zip"
        _write_zip(z, root, meta + wavs)
        return [z]
    for old in out_dir.glob(f"{kit_name}_part*.zip"):
        old.unlink()
    limit = parts_mb * 1024 * 1024
    parts: list[list[Path]] = [list(meta)]
    sizes = [sum(_deflated_size(p) for p in meta)]
    for p in wavs:
        sz = _deflated_size(p)
        if sizes[-1] + sz > limit and parts[-1]:
            parts.append([])
            sizes.append(0)
        parts[-1].append(p)
        sizes[-1] += sz
    out = []
    for i, group in enumerate(parts, 1):
        z = out_dir / f"{kit_name}_part{i}of{len(parts)}.zip"
        _write_zip(z, root, group)
        out.append(z)
    return out


def _deflated_size(p: Path) -> int:
    import zlib
    return len(zlib.compress(p.read_bytes(), 9)) + 200


def _write_zip(z: Path, root: Path, files: list[Path]) -> None:
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files:
            zf.write(p, (Path(root.name) / p.relative_to(root)).as_posix())


__all__ = ["build_kit", "safe_stem", "fit_to_bars", "loop_name", "zip_kit", "read_smpl_loop"]
