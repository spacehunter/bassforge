"""Source collectors. Each returns SourceItem dicts with provenance + licence, before audio checks.

Allowed licences: CC0-1.0, CC-BY-3.0, CC-BY-4.0 (attribution recorded in data/manifest.csv and
data/CREDITS.md). Anything else is never collected.
"""
import json
import re
from pathlib import Path

import numpy as np

from . import DATA
from .fsl_rules import LICENCES

ZENODO_FSL = "https://zenodo.org/records/3967852"
ZENODO_SE1 = "https://zenodo.org/records/13993751"
ZENODO_HSE = "https://zenodo.org/records/13769544"
CC0 = ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/")
CCBY4 = ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/")


def fsl10k(per_pack_cap=25):
    """On-topic CC0 / CC-BY loops from the Freesound Loop Dataset (selected by fetch_fsl10k.py)."""
    root = DATA / "raw" / "fsl10k"
    items, per_pack = [], {}
    for line in open(root / "selected.jsonl"):
        m = json.loads(line)
        p = root / "audio" / f"{m['id']}.wav"
        if not p.exists():
            continue
        pack = m.get("pack_name") or f"user:{m['username']}"
        per_pack[pack] = per_pack.get(pack, 0) + 1
        if per_pack[pack] > per_pack_cap:  # stop one big pack dominating a category
            continue
        lic, lic_url = LICENCES[m["license"]]
        items.append({
            "source": "fsl10k", "source_id": f"fs{m['id']}", "path": str(p),
            "url": f"https://freesound.org/people/{m['username']}/sounds/{m['id']}/",
            "author": m["username"], "licence": lic, "licence_url": lic_url,
            "via": ZENODO_FSL, "text_cat": m["cat"], "bpm": (m.get("annotations") or {}).get("bpm"),
            "tags": [t.lower() for t in m.get("tags", [])], "name": m.get("name", ""), "pack": pack,
            "kind": "loop",
        })
    return items


def edm_hse(n=300, seed=7):
    """WaivOps EDM-HSE house drum loops (CC-BY 4.0): full grooves only (kick + >= 3 other drums)."""
    root = DATA / "raw" / "waivops" / "edm_hse"
    labels = {d["note"]: d["label"] for d in json.load(open(root / "key_map_drum_note_labels.json"))["key_map_drum_note_labels"]}
    pool = []
    for p in sorted((root / "wav").rglob("*.wav")):
        k = p.stem
        j = root / "edm_hse_id_001-004_json" / f"{k}.json"
        if not j.exists():
            continue
        d = json.load(open(j))[k]
        if 36 not in d["pitch"] or len(d["pitch"]) < 4:
            continue
        pool.append((p, d))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    items = []
    for i in sorted(pick):
        p, d = pool[i]
        drums = sorted({" ".join(re.sub(r"(?<!^)([A-Z])", r" \1", labels.get(x, "")).lower().split()) for x in d["pitch"]} - {""})
        items.append({
            "source": "waivops_edm_hse", "source_id": f"hse_{p.stem}", "path": str(p),
            "url": f"{ZENODO_HSE} ({p.name})", "author": "Patchbanks / WaivOps",
            "licence": CCBY4[0], "licence_url": CCBY4[1], "via": ZENODO_HSE, "text_cat": "groove",
            "bpm": d["tempo"], "tags": drums, "name": p.name, "pack": "waivops/edm-hse", "kind": "loop",
        })
    return items


def syn_se1(notes_per_preset=6, max_midi=48):
    """WaivOps SYN-SE1 analog bass one-shots (CC-BY 4.0): low notes only, a few per preset."""
    root = DATA / "raw" / "waivops" / "syn_se1"
    meta = json.load(open(root / "syn_se1_id_001.json"))["files"]
    by_preset = {}
    for f in meta:
        nm = f["note"]
        mm = re.match(r"([A-G]#?)(-?\d)", nm)
        midi = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"].index(mm.group(1)) + 12 * (int(mm.group(2)) + 1)
        if midi <= max_midi:
            by_preset.setdefault(f["preset"], []).append((midi, f))
    items = []
    for preset, lst in sorted(by_preset.items()):
        lst.sort(key=lambda t: t[0])
        idx = np.linspace(0, len(lst) - 1, min(notes_per_preset, len(lst))).round().astype(int)
        for i in sorted(set(idx)):
            midi, f = lst[i]
            items.append({
                "source": "waivops_syn_se1", "source_id": f"se1_{Path(f['file']).stem}",
                "path": str(root / "wav" / f["file"]), "url": f"{ZENODO_SE1} ({f['file']})",
                "author": "Patchbanks / WaivOps", "licence": CCBY4[0], "licence_url": CCBY4[1],
                "via": ZENODO_SE1, "text_cat": "bass_oneshot", "bpm": None, "key": f["note"],
                "tags": [], "name": f["file"], "pack": f"waivops/syn-se1/preset{preset}", "kind": "oneshot",
            })
    return items


def synth(counts=None, seed=2026):
    """Bassforge's own procedural one-shots (CC0). Rendered by scripts/dataset/render_synth.py."""
    root = DATA / "raw" / "synth"
    items = []
    if not (root / "synth.jsonl").exists():
        return items
    for line in open(root / "synth.jsonl"):
        m = json.loads(line)
        items.append({
            "source": "bassforge_synth", "source_id": m["id"], "path": str(root / f"{m['id']}.wav"),
            "url": f"https://github.com/spacehunter/bassforge/blob/main/bassforge/dataset/synth.py (gen={m['gen']}, seed={m['seed']})",
            "author": "Bassforge (procedural, this repo)", "licence": CC0[0], "licence_url": CC0[1],
            "via": "bassforge/dataset/synth.py", "text_cat": m["category"], "bpm": None, "key": m.get("key"),
            "tags": m["words"], "name": m["what"], "pack": f"synth/{m['gen']}", "kind": "oneshot",
        })
    return items
