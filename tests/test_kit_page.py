import csv
import json
import re
import zipfile

import numpy as np
import soundfile as sf

from bassforge.audio import read_smpl_loop
from bassforge.kit import build_kit, category_for_folder, safe_stem
from bassforge.page import build_page
from bassforge.tones.synth import loop_length


def test_safe_stem():
    assert safe_stem("Bäss Drop #1 (final).wav ") == "Bass_Drop_1_final_wav"
    assert len(safe_stem("x" * 100)) == 40
    assert category_for_folder("02_BassDrops") == "drops"
    assert category_for_folder("deep_house_loops") == "loops"
    assert category_for_folder("bass-atmospheric") == "pressure"
    assert category_for_folder("random") is None


def _model_folder(tmp_path):
    m = tmp_path / "model"
    (m / "deephouse_loops").mkdir(parents=True)
    (m / "bass drops").mkdir()
    (m / "junk").mkdir()
    sr = 44100
    t = np.arange(int(sr * 8.3)) / sr  # ~4.2 bars at 122 BPM, 44.1k, 16-bit stereo
    loop = 0.5 * np.sin(2 * np.pi * 55 * t)
    sf.write(m / "deephouse_loops" / "groove one.wav", np.c_[loop, loop], sr, subtype="PCM_16")
    sf.write(m / "bass drops" / "Dröp ünö.wav", 0.99 * np.sin(2 * np.pi * 40 * t[:sr]) + 0.05,
             sr, subtype="FLOAT")
    (m / "manifest.csv").write_text("file,licence\ngroove one.wav,CC0-1.0 test\n")
    return m


def test_kit_build(tmp_path, tones_dir):
    res = build_kit(tmp_path / "kits", tones_dir=tones_dir, model_dirs=[_model_folder(tmp_path)],
                    kit_name="BF_Test", model_licence="CC-BY test")
    root = tmp_path / "kits" / "BF_Test"
    rows = list(csv.DictReader((root / "manifest.csv").open()))
    assert len(rows) == res["files"]
    files = [r["file"] for r in rows]
    assert "01_DeepHouse_Loops/DH_groove_one_122bpm_4bar.wav" in files
    assert any(f.startswith("02_BassDrops/Drop_") for f in files)
    assert "07_TestTones/Sine40Hz_30s.wav" in files
    assert "06_LowFreq_Infra/Infra10Hz_30s.wav" in files
    assert "09_BassTest_Loops/BT_Sub40_122bpm_4bar.wav" in files
    assert any("junk" in w for w in res["warnings"])
    for r in rows:
        assert r["source"] in ("code", "model") and r["licence"]
        p = root / r["file"]
        assert r["file"].count("/") == 1  # one folder level under the kit root
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,40}\.wav", p.name), p.name
        assert len(f"/BF_Test/{r['file']}") < 256
        info = sf.info(p)
        assert info.samplerate == 48000 and info.subtype == "PCM_24" and info.channels in (1, 2)
    lic = {r["file"]: r["licence"] for r in rows}
    assert lic["01_DeepHouse_Loops/DH_groove_one_122bpm_4bar.wav"] == "CC0-1.0 test"
    loop = root / "01_DeepHouse_Loops/DH_groove_one_122bpm_4bar.wav"
    x, _ = sf.read(loop)
    assert len(x) == loop_length(4, 122)
    assert read_smpl_loop(loop) == (0, len(x) - 1)
    drop = next(root / f for f in files if f.startswith("02_BassDrops/"))
    y, _ = sf.read(drop)
    assert np.max(np.abs(y)) < 10 ** (-1 / 20) and abs(y.mean()) < 1e-3
    with zipfile.ZipFile(res["zips"][0]) as z:
        names = z.namelist()
    assert "BF_Test/manifest.csv" in names and "BF_Test/07_TestTones/Sine40Hz_30s.wav" in names


def test_kit_split_zip(tmp_path, tones_dir):
    res = build_kit(tmp_path / "k", tones_dir=tones_dir, kit_name="Parts", zip_parts_mb=8)
    assert len(res["zips"]) > 1
    seen = []
    for z in res["zips"]:
        assert (tmp_path / "k" / z).stat().st_size < 8.5 * 1024 * 1024
        with zipfile.ZipFile(z) as zf:
            seen += zf.namelist()
    assert len(seen) == len(set(seen)) == res["files"] + 2  # + manifest + README


def test_page_embed_and_files(tmp_path, tones_dir):
    res = build_kit(tmp_path / "kits", tones_dir=tones_dir, kit_name="P")
    root = tmp_path / "kits" / "P"
    # embed: only the speaker tests, to keep the test fast
    sub = tmp_path / "small"
    (sub / "08_SpeakerTest").mkdir(parents=True)
    for p in (root / "08_SpeakerTest").glob("ChanID_*.wav"):
        (sub / "08_SpeakerTest" / p.name).write_bytes(p.read_bytes())
    r = build_page(sub, tmp_path / "e.html", title="Small batch", audio="embed")
    html = (tmp_path / "e.html").read_text()
    assert r["audio"] == "embed" and r["clips"] == 4
    assert html.count('type="text/plain" id="b-c') == 4
    assert "Loud test material" in html and "Infra" in html
    assert "localStorage" in html and "Export JSON" in html
    for g in ("keep", "maybe", "reject"):
        assert f'"{g}"' in html
    r = build_page(root, root / "grading.html", audio="files")
    html = (root / "grading.html").read_text()
    data = json.loads(re.search(r"const DATA = (.*?);\n", html).group(1))
    assert r["clips"] == res["files"]
    cats = [c["name"] for c in data["categories"]]
    assert "07_TestTones" in cats and "08_SpeakerTest" in cats
    src = data["categories"][0]["clips"][0]["src"]
    assert (root / src).exists()


def test_model_sections_and_variants(tmp_path):
    """Model manifest.csv may carry description/section/variant; the page groups by section and
    marks LoRA vs base clips."""
    m = tmp_path / "model"
    (m / "pressure").mkdir(parents=True)
    sr = 48000
    t = np.arange(sr) / sr
    tone = 0.5 * np.sin(2 * np.pi * 45 * t)
    for name in ("Bass_Extreme_01", "Bass_Clean_01", "Bass_Extreme_01_BASE"):
        sf.write(m / "pressure" / f"{name}.wav", tone, sr, subtype="PCM_24")
    (m / "manifest.csv").write_text(
        "file,licence,description,section,variant\n"
        "Bass_Extreme_01.wav,L,reese bass,Extreme bass,LoRA bf_run1 step4000\n"
        "Bass_Clean_01.wav,L,clean sub,Clean bass,LoRA bf_run1 step4000\n"
        "Bass_Extreme_01_BASE.wav,L,reese bass,Extreme bass,BASE (no LoRA)\n")
    build_kit(tmp_path / "k", model_dirs=[m], kit_name="S")
    root = tmp_path / "k" / "S"
    rows = {r["file"]: r for r in csv.DictReader((root / "manifest.csv").open())}
    r = rows["04_Bass_Pressure/Bass_Extreme_01_BASE.wav"]
    assert (r["section"], r["variant"], r["description"]) == ("Extreme bass", "BASE (no LoRA)", "reese bass")
    build_page(root, tmp_path / "p.html", audio="files")
    html = (tmp_path / "p.html").read_text()
    data = json.loads(re.search(r"const DATA = (.*?);\n", html).group(1))
    secs = {c["name"]: [x["variant"] for x in c["clips"]] for c in data["categories"]}
    assert sorted(secs) == ["Clean bass", "Extreme bass"]
    build_page(root, tmp_path / "o.html", audio="files", order=["Extreme bass"])
    data = json.loads(re.search(r"const DATA = (.*?);\n", (tmp_path / "o.html").read_text()).group(1))
    assert [c["name"] for c in data["categories"]] == ["Extreme bass", "Clean bass"]
    assert sorted(secs["Extreme bass"]) == ["BASE (no LoRA)", "LoRA bf_run1 step4000"]
    assert "badge" in html and "variant:" in html
    ext = {x["name"]: x for c in data["categories"] for x in c["clips"]}
    lora, base = ext["Bass_Extreme_01"], ext["Bass_Extreme_01_BASE"]
    assert lora["pair"] == base["id"] and base["pair"] == lora["id"] and "pair" not in ext["Bass_Clean_01"]
    assert "Copy grades" in html and "pairCard" in html


def test_three_way_groups(tmp_path):
    """bf_run2 | bf_run1 (_R1) | base (_BASE) on the same prompt form one ordered group; a loop's
    kit name (_122bpm_4bar after the suffix) still groups, and a lone clip stays single."""
    m = tmp_path / "model"
    (m / "loops").mkdir(parents=True)
    sr = 48000
    n = loop_length(4, 122)
    t = np.arange(n) / sr
    loop = 0.4 * np.sin(2 * np.pi * 55 * t)
    names = {"DH_Bassline_Dm_01_BASE": "BASE (no LoRA)", "DH_Bassline_Dm_01": "LoRA bf_run2 step4000",
             "DH_Bassline_Dm_01_R1": "LoRA bf_run1 step4000", "DH_Bassline_Dm_02": "LoRA bf_run2 step4000"}
    lines = ["file,licence,description,section,variant"]
    for name, var in names.items():
        sf.write(m / "loops" / f"{name}.wav", np.c_[loop, loop], sr, subtype="PCM_24")
        lines.append(f"{name}.wav,L,bassline loop,Deep house basslines,{var}")
    (m / "manifest.csv").write_text("\n".join(lines) + "\n")
    build_kit(tmp_path / "k", model_dirs=[m], kit_name="T")
    build_page(tmp_path / "k" / "T", tmp_path / "p.html", audio="files")
    html = (tmp_path / "p.html").read_text()
    data = json.loads(re.search(r"const DATA = (.*?);\n", html).group(1))
    clips = {x["name"]: x for c in data["categories"] for x in c["clips"]}
    lead = clips["DH_Bassline_Dm_01_122bpm_4bar"]
    order = [next(c["name"] for c in clips.values() if c["id"] == i) for i in lead["group"]]
    assert order == ["DH_Bassline_Dm_01_122bpm_4bar", "DH_Bassline_Dm_01_R1_122bpm_4bar",
                     "DH_Bassline_Dm_01_BASE_122bpm_4bar"]
    assert "group" not in clips["DH_Bassline_Dm_02_122bpm_4bar"]
    assert "Which is best?" in html and "pair" not in lead
