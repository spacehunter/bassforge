"""Small phone page: a few round-2 training loops before and after Demucs drum removal.

Usage: ~/bassforge-data/venv/bin/python -I scripts/dataset/demucs_examples_page.py <out.html> <clip id> [...]
Clip ids are round-1 training ids that `build_run2_loops.py` kept as "<id>_nodrums".
"""
import base64
import csv
import html
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path.home() / "bassforge-data"


def mp3(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-c:a", "libmp3lame", "-b:a", "160k", "-f", "mp3", "-"],
                       capture_output=True, check=True)
    return base64.b64encode(r.stdout).decode()


def main():
    out, ids = Path(sys.argv[1]), sys.argv[2:]
    items = {json.loads(line)["id"]: json.loads(line) for line in open(DATA / "manifest_train.jsonl")}
    run2 = {json.loads(line)["id"]: json.loads(line) for line in open(DATA / "manifest_train_run2.jsonl")}
    stems = {json.loads(line)["id"]: json.loads(line) for line in open(DATA / "stems" / "stems.jsonl")}
    src = {r["source_id"]: r for r in csv.DictReader(open(ROOT / "data" / "manifest.csv"))}
    cards = []
    for i in ids:
        it, new = items[i], run2[f"{i}_nodrums"]
        s = stems[i]
        tot = sum(s[k + "_rms"] ** 2 for k in ("drums", "bass", "other", "vocals"))
        r = src[it["source_id"]]
        cards.append(f"""<div class=card><div class=name>{html.escape(i)}</div>
<div class=meta>{html.escape(r['author'])} · {html.escape(r['licence'])} ·
<a href="{html.escape(r['source_url'])}">source</a> · drums were {100 * s['drums_rms'] ** 2 / tot:.0f}% of the energy</div>
<div class=lbl>Original training loop (round 1)</div>
<audio controls preload=none src="data:audio/mpeg;base64,{mp3(it['path'])}"></audio>
<div class=lbl>Drumless (Demucs bass + other stems), round 2</div>
<audio controls preload=none src="data:audio/mpeg;base64,{mp3(new['path'])}"></audio>
<div class=cap>Round-1 caption: {html.escape(it['caption'])}<br>Round-2 caption: {html.escape(new['caption'])}</div></div>""")
    out.write_text(f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1"><meta name=color-scheme content=dark>
<title>Bassforge round 2: Demucs drum removal examples</title><style>
body{{margin:0;padding:12px;background:#0e0f12;color:#e9eaee;font:16px/1.4 -apple-system,system-ui,sans-serif}}
h1{{font-size:20px}}.card{{background:#181a20;border:1px solid #2a2d36;border-radius:14px;padding:12px;margin:12px 0}}
.name{{font:600 15px ui-monospace,monospace}}.meta,.cap{{color:#9aa0ad;font-size:13px;margin:4px 0}}a{{color:#4fb3ff}}
.lbl{{font-size:13px;margin-top:10px;color:#cfe0ff}}audio{{width:100%;margin-top:4px}}</style></head><body>
<h1>Round 2 training data: bassline loops before and after drum removal</h1>
<p class=meta>Training loops only (CC0 / CC-BY sources), not model output. Headphones: phone speakers play almost nothing
under 100 Hz. Players stop each other.</p>{''.join(cards)}
<script>const a=[...document.querySelectorAll('audio')];a.forEach(x=>x.addEventListener('play',()=>a.forEach(y=>y!==x&&y.pause())))</script>
</body></html>""")
    print(out, round(out.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
