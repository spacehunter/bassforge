"""One self-contained, phone-friendly grading page per batch.

Audio modes:
  embed  MP3 previews (ffmpeg/libmp3lame) inside the HTML as base64. One file that works
         as a harness attachment and on a phone. Previews only: grade the sound, load the
         WAVs on the Blackbox.
  files  <audio src> points at the WAVs next to the page (relative paths). Use when the
         page sits in the kit folder.
  auto   embed if the estimated page size fits `max_mb`, else files.
"""

from __future__ import annotations

import base64
import csv
import html
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .template import PAGE_TEMPLATE

MP3_KBPS = 128
VARIANT_SUFFIX = re.compile(r"_(BASE|R1)(?=_|$)")


def _variant_rank(c: dict) -> int:
    m = VARIANT_SUFFIX.search(c["name"])
    return {None: 0, "R1": 1, "BASE": 2}[m.group(1) if m else None]


def _load_clips(src: Path) -> tuple[Path, list[dict]]:
    """Read clips from a kit folder (manifest.csv) or a tones folder (index.json)."""
    if (src / "manifest.csv").exists():
        with (src / "manifest.csv").open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        # a "section" column (model clips) splits a kit folder into finer page sections
        return src, [{"file": r["file"], "category": r.get("section") or r["category"],
                      "source": r["source"], "licence": r["licence"], "seconds": float(r["seconds"]),
                      "desc": r.get("description", ""), "variant": r.get("variant", "")}
                     for r in rows]
    if (src / "index.json").exists():
        idx = json.loads((src / "index.json").read_text())
        groups = idx.get("groups", {})
        return src, [{"file": r["file"], "category": groups.get(r["group"], r["group"]),
                      "source": r["source"], "licence": r["licence"], "seconds": r["seconds"],
                      "desc": r["desc"]} for r in idx["files"]]
    # bare folder of WAVs: category = sub-folder
    wavs = sorted(src.rglob("*.wav"))
    import soundfile as sf
    return src, [{"file": p.relative_to(src).as_posix(), "category": p.parent.name,
                  "source": "?", "licence": "?", "seconds": sf.info(p).duration, "desc": ""}
                 for p in wavs]


def _mp3(path: Path, kbps: int = MP3_KBPS) -> bytes:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found: install it or use --audio files")
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-c:a", "libmp3lame", "-b:a", f"{kbps}k",
         "-f", "mp3", "-"], capture_output=True, check=True)
    return r.stdout


def build_page(src: str | Path, out_html: str | Path, title: str | None = None,
               audio: str = "auto", max_mb: float = 24.0, kbps: int = MP3_KBPS,
               order: list[str] | None = None) -> dict:
    src = Path(src).resolve()
    out_html = Path(out_html).resolve()
    out_html.parent.mkdir(parents=True, exist_ok=True)
    base, clips = _load_clips(src)
    title = title or src.name
    batch = re.sub(r"[^A-Za-z0-9_-]+", "_", title)

    if audio == "auto":
        est = sum(c["seconds"] for c in clips) * kbps * 1000 / 8 * 4 / 3 / 1e6 + 0.2
        audio = "embed" if est <= max_mb else "files"

    blobs: dict[str, str] = {}
    for i, c in enumerate(clips):
        c["id"] = f"c{i}"
        c["name"] = Path(c["file"]).stem
        if audio == "embed":
            blobs[c["id"]] = base64.b64encode(_mp3(base / c["file"], kbps)).decode()
            c["src"] = None
        else:
            import os
            c["src"] = Path(os.path.relpath(base / c["file"], out_html.parent)).as_posix()

    # A/B(/C) groups: the same prompt and seed rendered by several models. Twins share a name
    # minus a variant suffix: "_BASE" (base model) or "_R1" (the previous LoRA run).
    # Order in a group: the newest LoRA (no suffix), then _R1, then _BASE.
    twins: dict[tuple[str, str], list[dict]] = {}
    for c in clips:
        twins.setdefault((c["category"], VARIANT_SUFFIX.sub("", c["name"])), []).append(c)
    for group in twins.values():
        if len(group) < 2 or len({c.get("variant", "") for c in group}) < len(group):
            continue
        group.sort(key=_variant_rank)
        if _variant_rank(group[0]) != 0:
            continue  # no newest-LoRA clip left (rejected): nothing to compare it with
        ids = [c["id"] for c in group]
        for c in group:
            c["group"] = ids
        if len(group) == 2:  # kept for older pages/tests: two-way pairs also carry "pair"
            group[0]["pair"], group[1]["pair"] = ids[1], ids[0]

    cats: dict[str, list[dict]] = {}
    for c in clips:
        cats.setdefault(c["category"], []).append(c)
    if order:  # listed sections first, in the given order; the rest keep their order
        rank = {name: i for i, name in enumerate(order)}
        cats = dict(sorted(cats.items(), key=lambda kv: rank.get(kv[0], len(rank))))

    data = {"batch": batch, "title": title, "audio": audio,
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "categories": [{"name": k, "clips": v} for k, v in cats.items()]}
    blob_tags = "\n".join(f'<script type="text/plain" id="b-{k}">{v}</script>'
                          for k, v in blobs.items())
    page = (PAGE_TEMPLATE
            .replace("__TITLE__", html.escape(title))
            .replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
            .replace("__BLOBS__", blob_tags))
    out_html.write_text(page)
    return {"html": str(out_html), "clips": len(clips), "audio": audio,
            "mb": round(out_html.stat().st_size / 1e6, 2)}
