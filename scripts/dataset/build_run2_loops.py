"""Round-2 loop data: drumless basslines, atmospheric pads that really have bass, and deep house
grooves that are 122 BPM four-on-the-floor with a clear bassline.

Reads the signed-off round-1 manifest and the Demucs stems from `separate_loops.py`, writes
`~/bassforge-data/clips_run2/<category>/*.wav`, `~/bassforge-data/manifest_train_run2.jsonl`
(every non-loop clip of round 1 unchanged + the new loop clips), a decision log
`~/bassforge-data/run2_loops_report.json`, and adds one licence row per derived clip to
`data/manifest.csv` (source "bassforge_derived": derived from source X, same licence).

Rules (docs/training-plan.md §9):
  bassline   drum stem < 2 % of the energy: original kept as is. 2-60 %: drums removed (Demucs
             bass + other stems). > 60 %: dropped (a drum loop, not a bassline). Then dropped if the
             drum-stripped result still measures drums (bassforge.train.loopcheck), is only kick residue
             (a four-on-the-floor low-band pulse) or has no bass below 120 Hz.
  atmos_bass drums removed the same way. Kept if it has bass below 120 Hz. A pad without bass, at
             122 BPM or unpulsed, with a detected key, is layered with a drumless 122 BPM bassline in
             the same key (or its relative key); otherwise dropped.
  groove     only 122 BPM, only four-on-the-floor kick (a kick on at least 14 of the 16 beats, on the
             grid from the first sample). A groove that already has a bassline (Demucs bass >= 25 %) is
             kept (never a WaivOps loop: drum renders, the kick lands in the bass stem); a drums-only groove gets a drumless 122 BPM bassline mixed in (each bassline used at
             most twice). Everything else is dropped.
  Drum bleed (bassforge.train.loopcheck) is checked only on audio Demucs removed drums from.
Captions keep the round-1 grammar with a fixed head per category so prompts can ask for it:
  "bassline loop, solo bass, ...", "atmospheric pad with bass, ...",
  "deep house groove, four-on-the-floor kick, bassline, ...".

Usage: ~/bassforge-data/venv/bin/python -I scripts/dataset/build_run2_loops.py [--no-separated]
  --no-separated: use no Demucs audio at all (loops that need drum removal are dropped instead).
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bassforge.dataset import analysis as an  # noqa: E402
from bassforge.dataset.curate import CATEGORY_TEXT, normalise  # noqa: E402
from bassforge.train import loopcheck  # noqa: E402

DATA = Path.home() / "bassforge-data"
SR = 44100
BPM = 122.0
BEAT = 60 / BPM
LOOP_N = int(round(16 * BEAT * SR))  # 4 bars at 122 BPM, the round-1 clip length

DRUM_KEEP_MAX = 0.02     # drum stem share below which the original is used untouched
DRUM_STRIP_MAX = 0.60    # above this the "bassline" is a drum loop
GROOVE_BASS_MIN = 0.25   # a groove with at least this bass share already has a bassline
DRUM_WORDS = ["kick", "clap", "closed hat", "open hat", "rimshot", "shaker", "snare", "conga", "bongo",
              "tom", "ride", "crash", "cowbell", "tambourine", "percussion"]
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
DEMUCS = ("Demucs 4.0.1 htdemucs (code MIT; the weights carry no stated licence, "
          "see docs/training-plan.md §9)")


def shares(s):
    tot = sum(s[k + "_rms"] ** 2 for k in ("drums", "bass", "other", "vocals")) + 1e-12
    return s["drums_rms"] ** 2 / tot, s["bass_rms"] ** 2 / tot


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SR
    return np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]


def stems(rec, names):
    d = DATA / "stems" / rec["category"] / rec["id"]
    return sum(load(d / f"{n}.flac") for n in names)


def fit(x, n=LOOP_N):
    return x[:n] if len(x) >= n else np.pad(x, ((0, n - len(x)), (0, 0)))


def rms(x):
    return float(np.sqrt((x ** 2).mean()) + 1e-12)


def key_norm(key):
    """'A minor' -> (9, 'minor'); None if absent."""
    if not key or " " not in key:
        return None
    n, mode = key.split(" ", 1)
    n = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}.get(n, n)
    return (NOTES.index(n), mode) if n in NOTES else None


def compatible(k1, k2):
    """Same key, or relative major/minor."""
    a, b = key_norm(k1), key_norm(k2)
    if not a or not b:
        return False
    if a == b:
        return True
    rel = (a[0] + 9) % 12 if a[1] == "major" else (a[0] + 3) % 12
    return a[1] != b[1] and rel == b[0]


def four_on_floor(drums, bpm=BPM):
    """True when a kick lands on >= 14 of the 16 beats from sample 0 (+-25 ms) and the beats
    carry clearly more low-band energy than the off-beat 8ths."""
    from scipy.signal import butter, sosfiltfilt
    beat = 60 / bpm
    n = int(round(16 * beat * SR))
    m = drums.mean(1)
    if len(m) < n - int(0.03 * SR):
        return False
    lo = sosfiltfilt(butter(4, [35, 150], btype="band", fs=SR, output="sos"), m[:n])
    k = int(0.01 * SR)
    env = np.sqrt(np.convolve(lo ** 2, np.ones(k) / k, mode="same"))
    w = int(0.025 * SR)

    def peak(t):
        i = int(round(t * SR))
        return env[max(0, i - w): i + w].max() if i < len(env) else 0.0

    on = np.array([peak(b * beat) for b in range(16)])
    off = np.array([peak((b + 0.5) * beat) for b in range(16)])
    ref = np.median(on) + 1e-9
    hits = (on > 0.5 * env.max()).sum()
    return bool(hits >= 14 and np.median(off) < 0.75 * ref)


def caption(head, old, x, extra=(), key=None, bpm=BPM):
    """head + words kept from the round-1 caption (tags, not the old head or measured words) +
    fresh measured character words + 4 bars, 122 BPM, key, genre tail."""
    parts = [p.strip() for p in old.split(",")]
    tail = "deep house loop"
    keep = []
    measured = {"sub-heavy", "deep", "dark", "warm", "bright", "punchy", "dense", "wide stereo", "mono", "sustained"}
    for p in parts[1:]:
        if p.endswith(" bars") or p.endswith(" BPM") or p.startswith("key of") or p.endswith(" loop"):
            continue
        if p in measured or p in DRUM_WORDS or p in head or p == "snare big":
            continue
        keep.append(p)
    have = " ".join([head, *extra, *keep])
    words = [w for w in an.character_words(an.features(x), "loop") if w not in have]
    out = [head, *extra, *keep[:3], *words] + (["4 bars", f"{int(round(bpm))} BPM"] if bpm else [])
    if key:
        out.append(f"key of {key}")
    return ", ".join(out + [tail])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-separated", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    items = [json.loads(line) for line in open(DATA / "manifest_train.jsonl")]
    stem = {json.loads(line)["id"]: json.loads(line) for line in open(DATA / "stems" / "stems.jsonl")}
    src_rows = {r["source_id"]: r for r in csv.DictReader(open(ROOT / "data" / "manifest.csv"))}
    out_dir = DATA / "clips_run2"
    decisions, new_items, derived = [], [], []

    def emit(cat, cid, x, cap, parents, how, demucs, bpm=BPM, bars=4):
        x = normalise(fit(x) if bpm == BPM else x, "loop")
        p = out_dir / cat / f"{cid}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, x, SR, subtype="PCM_24")
        packs = [i["pack"] for i in parents]
        new_items.append({"id": cid, "path": str(p), "category": cat, "caption": cap, "seconds": round(len(x) / SR, 3),
                          "bars": bars, "bpm": bpm, "key": None, "source_id": "+".join(i["source_id"] for i in parents),
                          "pack": packs[0], "kind": "loop", "derived": how, "demucs": demucs})
        derived.append((cid, cat, parents, how, demucs, cap, bpm, len(x)))

    def log(it, cat, decision, **kw):
        decisions.append({"id": it["id"], "category": cat, "decision": decision, **kw})

    def drumless(it):
        """(audio, demucs_used, reason) for a loop that should have no drums."""
        s = stem.get(it["id"])
        if s is None:
            return None, False, "no_stems"
        d, b = shares(s)
        if d < DRUM_KEEP_MAX:
            x, used = load(it["path"]), False
        elif d <= DRUM_STRIP_MAX and not a.no_separated:
            x, used = stems(it, ["bass", "other"]), True
        else:
            return None, False, "mostly_drums" if d > DRUM_STRIP_MAX else "needs_separation"
        m = loopcheck.measure(x, SR)
        # bleed check only where drums were removed: on untouched clips Demucs' drum stem is the
        # better judge (the 2-12 kHz transient measure also fires on pad and pluck textures)
        if used and loopcheck.drums_present(m):
            return None, used, "drum_bleed"
        if used and four_on_floor(x, it.get("bpm") or BPM):  # only the kick's tail is left in the bass stem
            return None, used, "kick_residue"
        return (x, m), used, None

    # 1. basslines
    bass_pool = []  # drumless 122 BPM basslines for layering: (item, audio, key)
    for it in [i for i in items if i["category"] == "bassline"]:
        res, used, why = drumless(it)
        if why:
            log(it, "bassline", "drop", reason=why)
            continue
        x, m = res
        if m["low120"] < loopcheck.LOW120_MIN:
            log(it, "bassline", "drop", reason="no_bass", low120=m["low120"])
            continue
        log(it, "bassline", "keep_separated" if used else "keep_original", **m)
        if it.get("bpm") and abs(it["bpm"] - BPM) < 0.01:
            bass_pool.append((it, x, it.get("key")))
        if used:
            emit("bassline", f"{it['id']}_nodrums", x, caption("bassline loop, solo bass", it["caption"], x,
                 key=it.get("key"), bpm=it.get("bpm")), [it], "drums removed", True, it.get("bpm"), it.get("bars"))
        else:  # untouched audio: same file, new caption head
            new_items.append({**it, "caption": it["caption"].replace("bassline loop", "bassline loop, solo bass", 1)})

    # 2. atmospheric pads
    use_count = {}
    for it in [i for i in items if i["category"] == "atmos_bass"]:
        res, used, why = drumless(it)
        if why:
            log(it, "atmos_bass", "drop", reason=why)
            continue
        x, m = res
        tempo_ok = it.get("bpm") is None or abs(it["bpm"] - BPM) < 0.01
        if m["low120"] >= loopcheck.LOW120_MIN:
            if used or not tempo_ok:
                cid = f"{it['id']}_nodrums" if used else it["id"]
                if used:
                    emit("atmos_bass", cid, x, caption(CATEGORY_TEXT["atmos_bass"], it["caption"], x, key=it.get("key"),
                         bpm=it.get("bpm")), [it], "drums removed", True, it.get("bpm"), it.get("bars"))
                else:
                    new_items.append(it)
            else:
                new_items.append(it)
            log(it, "atmos_bass", "keep_separated" if used else "keep_original", **m)
            continue
        if not tempo_ok or not it.get("key"):
            log(it, "atmos_bass", "drop", reason="no_bass", low120=m["low120"])
            continue
        cands = [b for b in bass_pool if compatible(it["key"], b[2]) and use_count.get(b[0]["id"], 0) < 2]
        if not cands:
            log(it, "atmos_bass", "drop", reason="no_bass_no_key_match", low120=m["low120"])
            continue
        b_it, bx, bkey = rng.choice(cands)
        use_count[b_it["id"]] = use_count.get(b_it["id"], 0) + 1
        pad = fit(x)
        bass = fit(bx) * (rms(pad) / rms(fit(bx))) * 10 ** (-1 / 20)
        mix = pad + bass
        m2 = loopcheck.measure(mix, SR)
        b_used = stem.get(b_it["id"]) and shares(stem[b_it["id"]])[0] >= DRUM_KEEP_MAX
        emit("atmos_bass", f"{it['id']}_with_{b_it['id']}", mix,
             caption(CATEGORY_TEXT["atmos_bass"], it["caption"], mix, key=it["key"]),
             [it, b_it], "pad layered with a drumless bassline in a matching key", bool(used or b_used))
        log(it, "atmos_bass", "layered", bass=b_it["id"], **m2)

    # 3. grooves
    grooves = [i for i in items if i["category"] == "deep_house_groove"]
    rng.shuffle(grooves)
    bass_122 = [b for b in bass_pool]
    rng.shuffle(bass_122)
    groove_use = {}
    for it in grooves:
        if not it.get("bpm") or abs(it["bpm"] - BPM) > 0.01:
            log(it, "deep_house_groove", "drop", reason="not_122_bpm")
            continue
        s = stem.get(it["id"])
        if s is None:
            log(it, "deep_house_groove", "drop", reason="no_stems")
            continue
        d, b = shares(s)
        x = load(it["path"])
        drums = stems(it, ["drums"])
        if not four_on_floor(drums):
            log(it, "deep_house_groove", "drop", reason="not_four_on_the_floor")
            continue
        words = [w for w in DRUM_WORDS[1:] if w in it["caption"]]
        head = "deep house groove, four-on-the-floor kick, bassline"
        if b >= GROOVE_BASS_MIN and it["pack"] != "waivops/edm-hse":  # WaivOps: drums only by construction
            m = loopcheck.measure(x, SR)
            if m["low120"] < loopcheck.LOW120_MIN:
                log(it, "deep_house_groove", "drop", reason="no_bass", low120=m["low120"])
                continue
            new_items.append({**it, "caption": caption(head, it["caption"], x, extra=words[:3])})
            log(it, "deep_house_groove", "keep_original", bass_share=round(b, 3), **m)
            continue
        cands = [bb for bb in bass_122 if groove_use.get(bb[0]["id"], 0) < 2]
        if not cands:
            log(it, "deep_house_groove", "drop", reason="bass_pool_used_up")
            continue
        cands.sort(key=lambda bb: groove_use.get(bb[0]["id"], 0))
        b_it, bx, bkey = cands[0]
        groove_use[b_it["id"]] = groove_use.get(b_it["id"], 0) + 1
        # drums-only source: use the drum stem when Demucs heard anything else in it (pads, stabs)
        dr = fit(drums if d < 0.9 and not a.no_separated else x)
        bass = fit(bx) * (rms(dr) / rms(fit(bx))) * 10 ** (-2 / 20)
        mix = dr + bass
        m = loopcheck.measure(mix, SR)
        if m["low120"] < loopcheck.LOW120_MIN:
            log(it, "deep_house_groove", "drop", reason="no_bass_after_mix", low120=m["low120"])
            continue
        b_used = shares(stem[b_it["id"]])[0] >= DRUM_KEEP_MAX
        emit("deep_house_groove", f"{it['id']}_with_{b_it['id']}", mix,
             caption(head, it["caption"], mix, extra=words[:3],
                     key=bkey),
             [it, b_it], "drum loop mixed with a drumless bassline", bool(b_used or d < 0.9))
        log(it, "deep_house_groove", "mixed", bass=b_it["id"], **m)

    # everything that isn't a loop category: unchanged
    loops = {"bassline", "atmos_bass", "deep_house_groove"}
    final = [i for i in items if i["category"] not in loops] + new_items
    with open(DATA / "manifest_train_run2.jsonl", "w") as fh:
        for i in final:
            fh.write(json.dumps(i) + "\n")
    json.dump(decisions, open(DATA / "run2_loops_report.json", "w"), indent=0)

    # licence rows: one per derived clip
    rows = list(csv.DictReader(open(ROOT / "data" / "manifest.csv")))
    fields = list(rows[0].keys())
    rows = [r for r in rows if r["source"] != "bassforge_derived"]
    for cid, cat, parents, how, demucs, cap, bpm, n in derived:
        ps = [src_rows[p["source_id"]] for p in parents]
        lic = " + ".join(dict.fromkeys(p["licence"] for p in ps))
        rows.append({
            "source_id": cid, "status": "kept_run2", "category": cat, "source": "bassforge_derived",
            "source_url": "derived from " + " + ".join(f"{p['source_id']} ({p['source_url']})" for p in ps),
            "author": " + ".join(dict.fromkeys(p["author"] for p in ps)), "licence": lic,
            "licence_url": " + ".join(dict.fromkeys(p["licence_url"] for p in ps)),
            "via": f"{how}; {DEMUCS}" if demucs else how, "date_fetched": "2026-12-06", "sha256": "",
            "duration_s": f"{n / SR:.3f}", "orig_sample_rate": "44100", "original_bpm": ps[0]["original_bpm"],
            "train_bpm": f"{bpm:.1f}" if bpm else "", "key": "", "segments": "1", "caption_example": cap})
    with open(ROOT / "data" / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    c = Counter((d["category"], d["decision"] + (":" + d["reason"] if "reason" in d else "")) for d in decisions)
    for k, v in sorted(c.items()):
        print(f"{k[0]:<18} {k[1]:<34} {v}")
    cats = Counter(i["category"] for i in final)
    print("run2 manifest:", dict(cats), "total", len(final))


if __name__ == "__main__":
    main()
