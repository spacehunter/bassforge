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
