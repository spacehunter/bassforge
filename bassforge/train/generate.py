"""Render kit candidates with a LoRA checkpoint or the base model.

Usage:
  python bassforge/train/generate.py --prompts data/prompts_kit.jsonl --lora ~/bassforge-runs/bf_run1/lora_step4000.safetensors \
      --out ~/bassforge-runs/bf_run1/gen/lora
  python bassforge/train/generate.py --prompts data/prompts_kit.jsonl --base-only --out ~/bassforge-runs/bf_run1/gen/base

Writes <out>/<section>/<id>.wav (44.1 kHz, 24-bit, raw: no fades on loops, 0.6 s of tail kept so
the exporter can cut whole bars) and <out>/gen.jsonl (one record per clip). Skips clips that exist.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sfxlib  # noqa: E402

LOOP_TAIL = 0.6  # seconds kept past the 4 bars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora", help="LoRA .safetensors (omit with --base-only)")
    ap.add_argument("--base-only", action="store_true", help="base model, only prompts marked base=true")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--only", nargs="*", help="only these sections")
    a = ap.parse_args()
    if not a.lora and not a.base_only:
        ap.error("--lora or --base-only")
    prompts = [json.loads(line) for line in open(a.prompts)]
    if a.base_only:
        prompts = [p for p in prompts if p.get("base")]
    if a.only:
        prompts = [p for p in prompts if p["section"] in a.only]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    model, _ = sfxlib.load_base()
    variant = "BASE (no LoRA)"
    if a.lora:
        sfxlib.load_lora(model, a.lora, a.strength)
        variant = f"LoRA {Path(a.lora).parent.name} {Path(a.lora).stem.replace('lora_', '')}"
    log = open(out / "gen.jsonl", "a")
    t0 = time.time()
    for i, p in enumerate(prompts):
        wav = out / p["section"] / f"{p['id']}.wav"
        if wav.exists():
            continue
        wav.parent.mkdir(parents=True, exist_ok=True)
        audio = sfxlib.generate(model, p["prompt"], p["seconds"], p["seed"], steps=a.steps,
                                cfg_scale=p.get("cfg", 7.0), fade=not p["loop"],
                                keep_tail=LOOP_TAIL if p["loop"] else 0.0)
        sfxlib.write_wav(wav, audio, subtype="PCM_24")
        log.write(json.dumps({**p, "file": str(wav), "variant": variant}) + "\n")
        log.flush()
        el = time.time() - t0
        print(f"[{i + 1}/{len(prompts)}] {p['id']} {el / (i + 1):.1f}s/clip", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
