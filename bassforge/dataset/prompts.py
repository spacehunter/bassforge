"""Generation prompts per category, in the same grammar as the training captions.

Caption grammar: <what it is>, <character words>, [<N> bars], [<BPM> BPM], [key of X / tuned to X], <genre tail>
Prompts reuse it, so the LoRA sees at inference exactly the words it was trained on.
Usage: python -I -m bassforge.dataset.prompts > data/prompts_eval.jsonl
"""
import itertools
import json
import random

KEYS = ["A minor", "F minor", "G minor", "C minor", "D minor", "E minor"]
NOTES = ["E1", "F1", "G1", "A1", "C2", "D2"]

TEMPLATES = {
    "deep_house_groove": (7.87, ["drum groove, kick, closed hat, open hat, clap, {char}, 4 bars, 122 BPM, deep house loop"],
                          ["punchy, warm", "shuffled, warm", "dark, minimal", "groovy, crisp"]),
    "bassline": (7.87, ["bassline loop, {char}, 4 bars, 122 BPM, key of {key}, deep house loop"],
                 ["deep, warm, mono", "sub-heavy, dark, dense", "clean, round, punchy", "acid, gritty"]),
    "atmos_bass": (7.87, ["atmospheric pad with bass, {char}, 4 bars, 122 BPM, key of {key}, deep house loop"],
                   ["warm, wide stereo", "dark, deep", "dub, chords, wide stereo"]),
    "sub_hit": (2.5, ["808 bass hit, sub bass, tuned, {char}, tuned to {note}, bass one-shot",
                      "sub bass hit, sub hit, deep, low frequency, {char}, tuned to {note}, bass one-shot"],
                ["clean, long tail", "distorted, punchy", "powerful, boom"]),
    "bass_oneshot": (1.0, ["analog bass one-shot, {char}, tuned to {note}, bass one-shot"],
                     ["deep, dark, punchy", "warm, wide stereo", "sub-heavy, dark"]),
    "bass_drop": (4.0, ["bass drop, sub drop, falling pitch, deep, {char}, bass fx"],
                  ["impact, clean sub", "impact, gritty", "clean sub, dark"]),
    "bass_sweep": (6.0, ["bass sweep, filter sweep, {char}, analog saw, warm, bass fx",
                         "riser, build up, rising pitch, sub rumble, tension, bass fx"],
                   ["rising", "falling"]),
    "bass_pressure": (4.0, ["sustained pressure bass, {char}, tuned to {note}, bass one-shot"],
                      ["reese bass, pressure, wide, growling", "clean sub bass, pure, deep, round",
                       "pressure bass, powerful, saturated, dense"]),
}


def prompts(per_cat=4, seed=1234):
    rng = random.Random(seed)
    out = []
    for cat, (sec, temps, chars) in TEMPLATES.items():
        combos = list(itertools.product(temps, chars))
        rng.shuffle(combos)
        for i, (t, ch) in enumerate(combos[:per_cat]):
            p = t.format(char=ch, key=rng.choice(KEYS), note=rng.choice(NOTES))
            out.append({"id": f"{cat}_{i}", "category": cat, "prompt": p, "seconds": sec,
                        "seed": rng.randrange(1, 10**6), "cfg": 7.0})
    return out


if __name__ == "__main__":
    for p in prompts():
        print(json.dumps(p))
