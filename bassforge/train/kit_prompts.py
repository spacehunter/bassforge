"""Kit candidate prompts: one section per grading-page section, in the training captions' words.

Each section maps to a model-output folder that `bassforge kit` understands (loops, drops,
sweeps, pressure, subhits, infra). Same prompt + seed is used for the LoRA and the base model,
so the A/B on the page is fair.
Usage: python -m bassforge.train.kit_prompts > data/prompts_kit.jsonl
       python -m bassforge.train.kit_prompts --batch02 > data/prompts_batch02.jsonl
       python -m bassforge.train.kit_prompts --retry data/prompts_kit.jsonl <model_dir>/rejects.json 1 > retry1.jsonl
"""
import itertools
import json
import random

KEYS = ["A minor", "F minor", "G minor", "C minor", "D minor", "E minor"]
NOTES = ["E1", "F1", "G1", "A1", "C2", "D2"]
LOW_NOTES = ["C1", "D1", "E1", "F1"]

# section: (folder, label, seconds, loop?, templates, character words)
SECTIONS = {
    "grooves": ("loops", "Deep house grooves", 7.87, True,
                # round 2: grooves are trained as 122 BPM four-on-the-floor drums + bassline
                ["deep house groove, four-on-the-floor kick, bassline, closed hat, clap, {char}, 4 bars, 122 BPM, "
                 "key of {key}, deep house loop",
                 "deep house groove, four-on-the-floor kick, bassline, open hat, clap, {char}, 4 bars, 122 BPM, "
                 "deep house loop"],
                ["sub-heavy, warm", "punchy, warm", "deep, dark", "groovy, warm", "funky, punchy", "minimal, dark"]),
    "basslines": ("loops", "Deep house basslines", 7.87, True,
                  # "sub-heavy" since Batch02: without it 3 of 12 bf_run2 basslines had no low end
                  ["bassline loop, solo bass, sub-heavy, {char}, mono, 4 bars, 122 BPM, key of {key}, deep house loop"],
                  ["deep, warm", "dark, dense", "punchy, groovy", "dub, deep", "analog, warm",
                   "acid, dark"]),
    "atmos": ("loops", "Atmospheric bass", 7.87, True,
              ["atmospheric pad with bass, {char}, 4 bars, 122 BPM, key of {key}, deep house loop"],
              ["warm, chords, deep", "dub, dark, dense", "rhodes, warm, sub-heavy", "organ, deep",
               "dark, deep, wide stereo", "chords, warm, groovy"]),
    "drops": ("drops", "Bass drops", 4.0, False,
              ["bass drop, sub drop, falling pitch, deep, {char}, bass fx"],
              ["impact, clean sub, dark", "impact, gritty, sub-heavy", "clean sub, dark, sustained",
               "impact, sub-heavy, wide stereo"]),
    "sweeps": ("sweeps", "Bass sweeps", 6.0, False,
               # riser prompts dropped after Batch01 (every riser render was rejected)
               ["bass filter sweep, bass sweep, {char}, analog saw, warm, sub-heavy, tuned to {note}, bass fx"],
               ["rising, resonant", "falling, dark", "rising, sustained"]),
    "pressure": ("pressure", "Pressure bass", 4.0, False,
                 ["sustained bass note, pressure bass, {char}, mono, tuned to {note}, bass one-shot"],
                 ["pressure, sub-heavy, deep", "pressure, dark, dense", "pressure, deep, wide"]),
    "extreme": ("pressure", "Extreme bass", 4.0, False,
                ["sustained bass note, reese bass, pressure, {char}, tuned to {note}, bass one-shot"],
                ["wide, growling, saturated, dense", "growling, distorted, dark", "wide, growling, sub-heavy"]),
    "powerful": ("pressure", "Powerful bass", 4.0, False,
                 ["sustained bass note, pressure bass, powerful, {char}, tuned to {note}, bass one-shot"],
                 ["saturated, dense, sub-heavy", "saturated, deep, mono", "dense, dark"]),
    "clean": ("pressure", "Clean bass", 4.0, False,
              ["sustained bass note, clean sub bass, pure, {char}, mono, tuned to {note}, bass one-shot"],
              ["deep, round", "round, sub-heavy", "deep, dark"]),
    "subhits": ("subhits", "Sub hits", 2.5, False,
                ["808 bass hit, sub bass, tuned, {char}, sub-heavy, tuned to {note}, bass one-shot",
                 "sub bass hit, sub hit, deep, low frequency, {char}, tuned to {note}, bass one-shot"],
                ["clean, long tail", "distorted, punchy", "powerful, boom", "clean, pitch glide"]),
    "lowfreq": ("infra", "Low-frequency content", 6.0, False,
                # rumble prompts dropped after Batch01: drones only
                ["sustained bass note, clean sub bass, pure, deep, low frequency, {char}, tuned to {low}, bass one-shot"],
                ["sub-heavy, dark", "sustained, mono", "dark, wide stereo"]),
}

# sections also rendered on the base model (no LoRA), first BASE_PER_SECTION prompts of each
BASE_SECTIONS = list(SECTIONS)  # every section gets 4 LoRA|Base A/B pairs
BASE_PER_SECTION = 4
# sections whose training clips often lack low end (risers, pads): extra candidates, appended
# with their own seed so the prompts above (and the base A/B renders) never change
EXTRA = {"atmos": 4, "sweeps": 4, "lowfreq": 4}


def prompts(per_section=12, seed=2026):
    rng = random.Random(seed)
    out = []
    for sec, (folder, label, seconds, loop, temps, chars) in SECTIONS.items():
        combos = list(itertools.product(temps, chars))
        rng.shuffle(combos)
        for i in range(per_section):
            t, ch = combos[i % len(combos)]
            p = t.format(char=ch, key=rng.choice(KEYS), note=rng.choice(NOTES), low=rng.choice(LOW_NOTES))
            out.append({"id": f"{sec}_{i + 1:02d}", "section": sec, "folder": folder, "label": label,
                        "prompt": p, "seconds": seconds, "loop": loop, "seed": rng.randrange(1, 10**6),
                        "cfg": 7.0, "base": sec in BASE_SECTIONS and i < BASE_PER_SECTION})
    rng = random.Random(seed + 1)
    for sec, n in EXTRA.items():
        folder, label, seconds, loop, temps, chars = SECTIONS[sec]
        combos = list(itertools.product(temps, chars))
        rng.shuffle(combos)
        for j in range(n):
            t, ch = combos[j % len(combos)]
            p = t.format(char=ch, key=rng.choice(KEYS), note=rng.choice(NOTES), low=rng.choice(LOW_NOTES))
            out.append({"id": f"{sec}_{per_section + j + 1:02d}", "section": sec, "folder": folder, "label": label,
                        "prompt": p, "seconds": seconds, "loop": loop, "seed": rng.randrange(1, 10**6),
                        "cfg": 7.0, "base": False})
    return out


# Batch02 (bf_run2): the loop sections plus the weak one-shot sections, every prompt rendered by
# bf_run2, bf_run1 and the base model with the same seed
BATCH02 = {"grooves": 12, "basslines": 12, "atmos": 12, "subhits": 8, "drops": 8}


def batch02_prompts(seed=2027):
    rng = random.Random(seed)
    out = []
    for sec, n in BATCH02.items():
        folder, label, seconds, loop, temps, chars = SECTIONS[sec]
        combos = list(itertools.product(temps, chars))
        rng.shuffle(combos)
        for i in range(n):
            t, ch = combos[i % len(combos)]
            p = t.format(char=ch, key=rng.choice(KEYS), note=rng.choice(NOTES), low=rng.choice(LOW_NOTES))
            out.append({"id": f"{sec}_{i + 1:02d}", "section": sec, "folder": folder, "label": label,
                        "prompt": p, "seconds": seconds, "loop": loop, "seed": rng.randrange(1, 10**6),
                        "cfg": 7.0, "base": True})
    return out


def retry_prompts(prompts_file, rejects_file, round_no=1, reasons=("no-low-end",)):
    """Re-render prompts whose clip was rejected for missing low end: same prompt with
    'sub-heavy' added after the head phrase (in the training captions that word was measured
    from the audio's low end), a new seed and id <id>r<round>."""
    rejects = {r["id"] for r in json.load(open(rejects_file))
               if r["reason"] in reasons and not r["variant"].startswith("BASE")}
    rng = random.Random(9000 + round_no)
    out = []
    for line in open(prompts_file):
        p = json.loads(line)
        if p["id"] not in rejects:
            continue
        head, rest = p["prompt"].split(", ", 1)
        if "sub-heavy" not in rest:
            rest = "sub-heavy, " + rest
        out.append({**p, "id": f"{p['id']}r{round_no}", "prompt": f"{head}, {rest}",
                    "seed": rng.randrange(1, 10**6), "base": False})
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--retry":  # --retry <prompts.jsonl> <rejects.json> [round]
        for p in retry_prompts(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1):
            print(json.dumps(p))
    elif len(sys.argv) > 1 and sys.argv[1] == "--batch02":
        for p in batch02_prompts():
            print(json.dumps(p))
    else:
        for p in prompts():
            print(json.dumps(p))
