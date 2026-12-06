"""Blackbox kit categories: folder names, aliases, tone-group mapping."""

from __future__ import annotations

import re

# key -> (folder on the SD card, short file prefix used for model clips)
CATEGORIES: dict[str, tuple[str, str]] = {
    "loops": ("01_DeepHouse_Loops", "DH"),
    "drops": ("02_BassDrops", "Drop"),
    "sweeps": ("03_BassSweeps", "Swp"),
    "pressure": ("04_Bass_Pressure", "Bass"),
    "subhits": ("05_SubHits", "Sub"),
    "infra": ("06_LowFreq_Infra", "LF"),
    "tones": ("07_TestTones", "TT"),
    "speaker": ("08_SpeakerTest", "SPK"),
    "bassloops": ("09_BassTest_Loops", "BT"),
}

# Categories whose clips are bar loops (BPM + bar count go in the file name).
LOOP_CATEGORIES = {"loops", "bassloops"}

# Code tone groups (bassforge.tones) -> kit category.
TONE_GROUP_TO_CATEGORY = {
    "sines": "tones",
    "sweeps": "tones",
    "infra": "infra",
    "lfe": "speaker",
    "speaker": "speaker",
    "grooves": "bassloops",
}

_ALIASES = {
    "loops": ["loops", "deephouse", "deephouseloops", "grooves", "dhloops", "dh"],
    "drops": ["drops", "bassdrops", "drop"],
    "sweeps": ["sweeps", "basssweeps", "sweep"],
    "pressure": ["pressure", "basspressure", "bass", "extreme", "powerful", "clean",
                 "atmospheric", "bassextreme", "basspowerful", "bassclean", "bassatmospheric"],
    "subhits": ["subhits", "subhit", "sub", "subs"],
    "infra": ["infra", "lowfreq", "lowfreqinfra", "infrasonic", "lowfrequency"],
    "tones": ["tones", "testtones"],
    "speaker": ["speaker", "speakertest", "soundcheck", "speakertests"],
    "bassloops": ["bassloops", "basstestloops", "basstest"],
}


def category_for_folder(name: str) -> str | None:
    """Map a model-output folder name (e.g. 'bass_drops', '02_BassDrops') to a category key."""
    key = re.sub(r"[^a-z]", "", name.lower())
    for cat, aliases in _ALIASES.items():
        if key in aliases or key == re.sub(r"[^a-z]", "", CATEGORIES[cat][0].lower()):
            return cat
    return None
