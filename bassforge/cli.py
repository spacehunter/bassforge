"""`bassforge` command line: tones, kit, page (+ optional plugin sub-commands).

Other packages add sub-commands without editing this file: a module listed in
PLUGIN_MODULES that exists and defines `register(subparsers)` is picked up
(e.g. `bassforge/dataset/cli.py` from the dataset task).
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

PLUGIN_MODULES = ["bassforge.dataset.cli", "bassforge.train.cli", "bassforge.generate.cli"]
DEFAULT_OUT = Path.home() / "bassforge" / "out"


def _tones(a: argparse.Namespace) -> int:
    from .tones import GROUPS, generate_all
    out = Path(a.out).expanduser()
    recs = generate_all(out, only=a.only, verbose=not a.quiet)
    secs = sum(r["seconds"] for r in recs)
    worst = max(r["true_peak_db"] for r in recs)
    print(f"{len(recs)} files, {secs / 60:.1f} min of audio, worst true peak {worst:.2f} dBTP -> {out}")
    if a.only:
        bad = set(a.only) - set(GROUPS)
        if bad:
            print(f"unknown groups: {', '.join(sorted(bad))}", file=sys.stderr)
            return 2
    return 0


def _kit(a: argparse.Namespace) -> int:
    from .kit import build_kit
    res = build_kit(Path(a.out).expanduser(), tones_dir=a.tones and Path(a.tones).expanduser(),
                    model_dirs=[Path(m).expanduser() for m in a.model], kit_name=a.name,
                    model_licence=a.model_licence, bpm=a.bpm, zip_parts_mb=a.split_mb)
    for w in res["warnings"]:
        print("warning:", w, file=sys.stderr)
    print(f"{res['files']} files -> {res['root']}")
    for z in res["zips"]:
        print(f"zip: {z} ({Path(z).stat().st_size / 1e6:.1f} MB)")
    return 0


def _page(a: argparse.Namespace) -> int:
    from .page import build_page
    src = Path(a.src).expanduser()
    out = Path(a.out).expanduser() if a.out else src.parent / f"{src.name}_grading.html"
    order = [s.strip() for s in a.order.split(",")] if a.order else None
    res = build_page(src, out, title=a.title, audio=a.audio, max_mb=a.max_mb, order=order)
    print(f"{res['clips']} clips, audio={res['audio']}, {res['mb']} MB -> {res['html']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bassforge", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("tones", help="generate the exact test-tone set (48 kHz / 24-bit WAV)")
    t.add_argument("--out", default=str(DEFAULT_OUT / "tones"), help="output folder (default %(default)s)")
    t.add_argument("--only", nargs="*", help="only these groups: sines infra sweeps lfe speaker grooves")
    t.add_argument("-q", "--quiet", action="store_true")
    t.set_defaults(func=_tones)

    k = sub.add_parser("kit", help="pack tones and model output into a Blackbox-ready kit + zip")
    k.add_argument("--tones", help="folder written by `bassforge tones` (has index.json)")
    k.add_argument("--model", action="append", default=[],
                   help="model output folder with category sub-folders (repeatable)")
    k.add_argument("--out", default=str(DEFAULT_OUT / "kits"), help="where the kit + zip go")
    k.add_argument("--name", default="Bassforge", help="kit root folder / zip name")
    k.add_argument("--model-licence", default="UNSET - fill in the model + training-data licence")
    k.add_argument("--bpm", type=float, default=122.0)
    k.add_argument("--split-mb", type=float, default=None,
                   help="write standalone zip parts under this size (e.g. 24 for attachments)")
    k.set_defaults(func=_kit)

    g = sub.add_parser("page", help="build a phone-friendly HTML grading page for a batch")
    g.add_argument("src", help="kit folder (manifest.csv), tones folder (index.json) or WAV folder")
    g.add_argument("--out", help="output .html (default: next to src)")
    g.add_argument("--title")
    g.add_argument("--audio", choices=["auto", "embed", "files"], default="auto")
    g.add_argument("--max-mb", type=float, default=24.0, help="auto: embed up to this page size")
    g.add_argument("--order", help="comma-separated section names to show first, in this order")
    g.set_defaults(func=_page)

    for mod in PLUGIN_MODULES:
        try:
            m = importlib.import_module(mod)
        except ModuleNotFoundError as e:
            if e.name and mod.startswith(e.name):
                continue
            raise
        m.register(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
