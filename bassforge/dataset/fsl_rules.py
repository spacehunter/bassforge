"""Licence filter and category rules for the Freesound Loop Dataset (FSL10K, Zenodo 3967852).

Only CC0 and CC-BY (3.0/4.0) loops pass. CC-BY-NC and Sampling+ are always rejected.
Category assignment is keyword based on the uploader's tags and sound name, then checked by ear-proxy
filters (clipping, sample rate, vocals) in curate.py.
"""
import re

LICENCES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "http://creativecommons.org/licenses/by/3.0/": ("CC-BY-3.0", "https://creativecommons.org/licenses/by/3.0/"),
    "http://creativecommons.org/licenses/by/4.0/": ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
}

EXCLUDE = {
    "vocal", "vocals", "voice", "voices", "speech", "sing", "singing", "singer", "choir", "acapella", "accapella",
    "rap", "spoken", "talk", "talking", "words", "female", "male", "girl", "man", "woman", "vox", "lyrics",
    "guitar", "piano", "rock", "metal", "jazz", "country", "orchestral", "orchestra", "violin", "cello", "flute",
    "hiphop", "hip-hop", "trap", "dnb", "drum-and-bass", "drumandbass", "jungle", "breakbeat", "breaks",
    "chiptune", "8bit", "8-bit", "glitch", "noise", "funny", "comedy", "reggae", "latin", "samba",
    "trance", "hardstyle", "hardcore", "gabber", "psytrance", "lofi", "lo-fi", "vinyl", "crackle",
}

GROOVE = {"house", "deep", "deephouse", "deep-house", "techno", "minimal", "tech-house", "techhouse", "groove",
          "garage", "disco", "nu-disco", "electro", "dance", "club", "edm"}
DRUMS = {"drums", "drum", "beat", "beats", "kick", "hihat", "hi-hat", "percussion", "perc", "groove", "loop"}
BASS = {"bass", "bassline", "sub", "sub-bass", "subbass", "808", "reese", "acid", "303", "tb303", "tb-303"}
PAD = {"pad", "pads", "atmosphere", "atmospheric", "ambient", "drone", "chord", "chords", "dub", "dubtechno",
       "dub-techno", "texture", "warm"}
FX = {"drop", "riser", "sweep", "uplifter", "downlifter", "impact", "build", "buildup", "build-up", "rise",
      "whoosh", "transition", "fx"}


def words(meta):
    s = {t.lower() for t in meta.get("tags", [])}
    s |= set(re.findall(r"[a-z0-9\-]+", meta.get("name", "").lower()))
    return s


def bpm_of(meta):
    b = (meta.get("annotations") or {}).get("bpm")
    try:
        return float(b) if b else None
    except (TypeError, ValueError):
        return None


def candidate_category(meta):
    """First-pass category from text only, or None. Order matters: FX > bass > pad > groove."""
    if meta["license"] not in LICENCES:
        return None
    w = words(meta)
    if w & EXCLUDE:
        return None
    bpm = bpm_of(meta)
    in_tempo = bpm is not None and 110 <= bpm <= 134
    if w & FX and ("bass" in w or "sub" in w or "drop" in w or "riser" in w or "sweep" in w):
        return "fx"
    if w & BASS and in_tempo and not ({"drums", "drum", "beat"} & w and "bass" not in w):
        return "bass"
    if w & PAD and (in_tempo or bpm is None):
        return "pad"
    if w & GROOVE and in_tempo:
        return "groove"
    return None
