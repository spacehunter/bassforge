"""Shared helpers: load Stable Audio Open 1.0, attach/load LoRA, generate clips.

Ported from Nova Blaster PR #59 (tools/sfx-lora/sfxlib.py). Bassforge changes: a 192-frame
window (8.92 s, so a 4-bar loop at 122 BPM fits with its tail), runs and latent caches under
BASSFORGE_RUNS (~/bassforge-runs), base weights from BASSFORGE_BASE (default: the Nova Blaster
copy in ~/novablaster-sfx/base, a symlink to the ComfyUI checkpoint), and no fade-out on loops.
"""
import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HOME = Path(os.environ.get("BASSFORGE_RUNS", Path.home() / "bassforge-runs"))
BASE = Path(os.environ.get("BASSFORGE_BASE", Path.home() / "novablaster-sfx" / "base"))
SR = 44100
# 192 latent frames (8.92 s) per training/generation window
WINDOW = 192 * 2048


def load_base(device="cuda", dtype=torch.bfloat16):
    from stable_audio_tools.models.factory import create_model_from_config
    from stable_audio_tools.models.utils import load_ckpt_state_dict

    cfg = json.load(open(BASE / "model_config.json"))
    model = create_model_from_config(cfg)
    sd = load_ckpt_state_dict(str(BASE / "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        print("unexpected keys:", len(unexpected))
    model.requires_grad_(False)
    model.eval()
    # VAE stays fp32 for clean decoding; DiT + T5 in bf16
    model.model.to(device, dtype)
    model.conditioner.to(device)
    model.pretransform.to(device)
    return model, cfg


def lora_config_dict(rank, alpha, include=None):
    return {"rank": rank, "alpha": alpha, "adapter_type": "lora", "include": include, "exclude": None}


def attach_lora(model, rank=16, alpha=16, include=None):
    """Attach LoRA to every nn.Linear in the DiT (model.model). Returns trainable params."""
    from stable_audio_tools.models.lora import LoRAParametrization, add_lora, get_lora_params

    cfg = {torch.nn.Linear: {"weight": partial(LoRAParametrization.from_linear, rank=rank, lora_alpha=alpha)}}
    add_lora(model.model, lora_config=cfg, include=include)
    params = list(get_lora_params(model.model))
    for p in params:
        p.data = p.data.float()
        p.requires_grad_(True)
    return params


def save_lora(model, path, meta):
    from stable_audio_tools.models.lora import get_lora_state_dict, save_lora_safetensors

    save_lora_safetensors(get_lora_state_dict(model.model), meta, str(path))


def load_lora(model, path, strength=1.0):
    from safetensors import safe_open
    from safetensors.torch import load_file
    from stable_audio_tools.models.lora import set_lora_strength

    with safe_open(str(path), "pt") as f:
        meta = json.loads(f.metadata()["lora_config"])
    attach_lora(model, rank=meta["rank"], alpha=meta["alpha"], include=meta.get("include"))
    sd = load_file(str(path))
    dev = next(model.model.parameters()).device
    own = model.model.state_dict()
    for k, v in sd.items():
        own[k].copy_(v.to(dev, own[k].dtype))
    if strength != 1.0:
        set_lora_strength(model.model, strength)
    return meta


@torch.no_grad()
def generate(model, prompt, seconds, seed, steps=100, cfg_scale=7.0, negative=None, fade=True,
             keep_tail=0.0):
    """Render one clip. Returns (n, 2) float32 at 44.1 kHz, `seconds` (+ keep_tail) long.

    fade: 30 ms fade-out at the end (one-shots). Loops pass fade=False and keep_tail so the
    exporter can cut whole bars itself."""
    from stable_audio_tools.inference.generation import generate_diffusion_cond

    cond = [{"prompt": prompt, "seconds_start": 0, "seconds_total": float(seconds)}]
    neg = [{"prompt": negative, "seconds_start": 0, "seconds_total": float(seconds)}] if negative else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = generate_diffusion_cond(
            model, steps=steps, cfg_scale=cfg_scale, conditioning=cond, negative_conditioning=neg,
            sample_size=WINDOW, sample_rate=SR, seed=seed, device="cuda",
            sampler_type="dpmpp-3m-sde", sigma_min=0.03, sigma_max=500,
        )
    audio = out[0].float().cpu().numpy().T  # (n, 2)
    n = int((seconds + keep_tail) * SR)
    audio = audio[:n]
    if fade:  # short fade-out so trimming never clicks
        f = min(len(audio), int(0.03 * SR))
        audio[-f:] *= np.linspace(1, 0, f)[:, None]
    return audio


def write_wav(path, audio, peak_db=-1.0, subtype="PCM_16"):
    peak = np.abs(audio).max() + 1e-9
    target = 10 ** (peak_db / 20)
    if peak > target:
        audio = audio * (target / peak)
    sf.write(str(path), audio, SR, subtype=subtype)
