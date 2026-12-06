"""LoRA fine-tune of Stable Audio Open 1.0 on Bassforge's deep house / bass clips.

Usage: python bassforge/train/train_lora.py --config configs/bf_run1.json

Ported from Nova Blaster PR #59 (tools/sfx-lora/train_lora.py). The config (JSON) holds: name,
manifest, rank, alpha, lr, warmup, steps, batch, save_every, eval_every, variants, include
(LoRA layer filter or null), prompts (eval prompt file), cat_weights, sample_by_pack, seed.
Writes ~/bassforge-runs/<name>/ : lora_step*.safetensors, samples/step*/..., log.jsonl

Bassforge changes (docs/training-plan.md section 2): 8.92 s window; augmentation never
pitch-shifts loops (their tempo must stay 122 BPM), one-shots move at most +-1 semitone with
the note / key in the caption transposed to match; gain augmentation as before.
"""
import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).parent))
import sfxlib  # noqa: E402

FRAMES = sfxlib.WINDOW // 2048


def load_clip(path):
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == sfxlib.SR, path
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    return a[:, :2]


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def transpose_caption(caption, semis):
    """Move 'tuned to G1' / 'key of A minor' in a caption by `semis` semitones."""
    import re

    def note(m):
        name, octave = _FLATS.get(m.group(1), m.group(1)), int(m.group(2))
        i = NOTE_NAMES.index(name) + semis
        return f"tuned to {NOTE_NAMES[i % 12]}{octave + i // 12}"

    def key(m):
        name = _FLATS.get(m.group(1), m.group(1))
        return f"key of {NOTE_NAMES[(NOTE_NAMES.index(name) + semis) % 12]} {m.group(2)}"

    caption = re.sub(r"tuned to ([A-G][#b]?)(-?\d)", note, caption)
    return re.sub(r"key of ([A-G][#b]?) (major|minor)", key, caption)


def resample_pitch(a, semis):
    """Pitch+speed shift by resampling (tape-style), keeps attack shape."""
    if semis == 0:
        return a
    import soxr
    ratio = 2 ** (semis / 12)
    return soxr.resample(a, sfxlib.SR * ratio, sfxlib.SR).astype(np.float32)


@torch.no_grad()
def encode_dataset(model, items, variants, cache, rng):
    """VAE-encode every clip `variants` times: variant 0 as is, others with random gain and,
    for one-shots only, a +-1 semitone tape shift with the caption's note/key moved to match."""
    if cache.exists():
        return torch.load(cache)
    out = []
    limit = sfxlib.WINDOW - 2048
    for i, it in enumerate(items):
        base = load_clip(it["path"])
        for v in range(variants):
            caption = it["caption"]
            a = base
            if v and it.get("kind") != "loop":
                semis = rng.choice([-1, 1])
                a = resample_pitch(base, semis)
                caption = transpose_caption(caption, semis)
            if len(a) > limit:  # long one-shot: cut with a 10 ms fade, never a hard edge
                a = a[:limit].copy()
                f = int(0.01 * sfxlib.SR)
                a[-f:] *= np.linspace(1, 0, f, dtype=np.float32)[:, None]
            gain = 10 ** (rng.uniform(-4, 1) / 20) if v else 1.0
            sec = len(a) / sfxlib.SR
            x = np.zeros((sfxlib.WINDOW, 2), np.float32)
            x[: len(a)] = a * gain
            xt = torch.from_numpy(x.T).unsqueeze(0).cuda()
            lat = model.pretransform.encode(xt)[0].to(torch.bfloat16).cpu()
            out.append({"lat": lat, "caption": caption, "seconds": round(sec, 3),
                        "frames": min(FRAMES, math.ceil(len(a) / 2048)), "cat": it["category"],
                        "pack": it.get("pack", "?"), "kind": it.get("kind", "oneshot")})
        if i % 100 == 0:
            print(f"encoded {i}/{len(items)}", flush=True)
    torch.save(out, cache)
    return out


def lr_at(step, cfg):
    w = cfg.get("warmup", 100)
    if step < w:
        return cfg["lr"] * (step + 1) / w
    p = (step - w) / max(1, cfg["steps"] - w)
    return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def balanced_sampler(data, rng, cat_weights, by_pack=False):
    """Sample a category (weighted), then (optionally) a pack within it, then a clip,
    so rare categories and small packs aren't drowned by big ones."""
    tree = {}
    for i, d in enumerate(data):
        key = d.get("pack", "?") if by_pack else "_"
        tree.setdefault(d["cat"], {}).setdefault(key, []).append(i)
    cats = sorted(tree)
    w = np.array([cat_weights.get(c, 1.0) for c in cats], float)
    w /= w.sum()
    while True:
        c = cats[rng.choice(len(cats), p=w)]
        packs = sorted(tree[c])
        if by_pack:
            sizes = np.array([len(tree[c][p]) for p in packs], float) ** 0.5  # sqrt: big packs still count more
            pk = packs[rng.choice(len(packs), p=sizes / sizes.sum())]
        else:
            pk = packs[0]
        yield int(rng.choice(tree[c][pk]))


def run_eval(model, prompts, outdir, steps=100):
    outdir.mkdir(parents=True, exist_ok=True)
    model.model.eval()
    for p in prompts:
        loop = "bars" in p["prompt"]
        a = sfxlib.generate(model, p["prompt"], p["seconds"], p["seed"], steps=steps, cfg_scale=p.get("cfg", 7.0),
                            fade=not loop)
        sfxlib.write_wav(outdir / f"{p['id']}.wav", a, subtype="PCM_24")
    model.model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    name = cfg["name"]
    run = sfxlib.HOME / name
    run.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(run / "config.json", "w"), indent=2)
    seed = cfg.get("seed", 1234)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pyrng = random.Random(seed)

    items = [json.loads(line) for line in open(cfg["manifest"])]
    prompts = [json.loads(line) for line in open(cfg["prompts"])]
    print(f"{len(items)} clips, {len(prompts)} eval prompts", flush=True)

    model, _ = sfxlib.load_base()
    import hashlib
    mh = hashlib.md5(open(cfg["manifest"], "rb").read()).hexdigest()[:8]
    (sfxlib.HOME / "cache").mkdir(parents=True, exist_ok=True)
    cache = sfxlib.HOME / "cache" / f"latents_{Path(cfg['manifest']).stem}_{mh}_v{cfg['variants']}.pt"
    data = encode_dataset(model, items, cfg["variants"], cache, pyrng)
    print(f"{len(data)} latent examples", flush=True)

    params = sfxlib.attach_lora(model, rank=cfg["rank"], alpha=cfg["alpha"], include=cfg.get("include"))
    if cfg.get("init_lora"):
        # continue from an earlier LoRA (same rank/alpha): copy its A/B weights into the fresh adapters
        from safetensors.torch import load_file
        own = model.model.state_dict()
        for k, v in load_file(cfg["init_lora"]).items():
            own[k].copy_(v.to(own[k].device, own[k].dtype))
        print("initialised from", cfg["init_lora"], flush=True)
    print(f"LoRA params: {sum(p.numel() for p in params) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.99), weight_decay=cfg.get("wd", 0.01))
    meta = sfxlib.lora_config_dict(cfg["rank"], cfg["alpha"], cfg.get("include"))
    sampler = balanced_sampler(data, rng, cfg.get("cat_weights", {}), cfg.get("sample_by_pack", False))
    model.model.train()
    log = open(run / "log.jsonl", "a")
    pad_w = cfg.get("pad_loss_weight", 0.2)
    bs = cfg["batch"]
    t0 = time.time()
    ema = None
    for step in range(cfg["steps"] + 1):
        if step > 0 and (step % cfg.get("save_every", cfg["eval_every"]) == 0 or step == cfg["steps"]):
            sfxlib.save_lora(model, run / f"lora_step{step}.safetensors", meta)
        if step % cfg["eval_every"] == 0 and (step > 0 or cfg.get("eval_at_0", False)):
            run_eval(model, prompts, run / "samples" / f"step{step}")
            print(f"eval step {step} done", flush=True)
            if step > 0:
                subprocess.run([sys.executable, str(Path(__file__).parent / "listen_proxy.py"),
                                str(run / "samples" / f"step{step}")])
        if step == cfg["steps"]:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        idx = [next(sampler) for _ in range(bs)]
        x0 = torch.stack([data[i]["lat"] for i in idx]).cuda().float()
        meta_b = [{"prompt": data[i]["caption"], "seconds_start": 0, "seconds_total": data[i]["seconds"]} for i in idx]
        mask = torch.full((bs, 1, FRAMES), pad_w, device="cuda")
        for j, i in enumerate(idx):
            mask[j, :, : min(FRAMES, data[i]["frames"] + 8)] = 1.0
        with torch.no_grad():
            cond = model.conditioner(meta_b, "cuda")
        t = torch.rand(bs, device="cuda")
        alphas, sigmas = torch.cos(t * math.pi / 2)[:, None, None], torch.sin(t * math.pi / 2)[:, None, None]
        noise = torch.randn_like(x0)
        xt = x0 * alphas + noise * sigmas
        target = noise * alphas - x0 * sigmas
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(xt, t, cond, cfg_dropout_prob=0.1)
        loss = (((out.float() - target) ** 2) * mask).sum() / (mask.sum() * x0.shape[1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 25 == 0:
            rec = {"step": step, "loss": round(loss.item(), 4), "ema": round(ema, 4), "lr": opt.param_groups[0]["lr"],
                   "sec": round(time.time() - t0), "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
