"""Phone-friendly HTML report: licence verdicts, dataset counts, and a listening page of training clips.

Usage: python -I scripts/dataset/build_report.py OUT.html [--per-cat 3] [--seed 5]
Clips are embedded as 192 kbps MP3 (for listening on a phone only; training uses the 24-bit WAVs).
Grade buttons save to the phone's localStorage; "Copy grades" puts them on the clipboard.
"""
import argparse
import base64
import html
import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bassforge.dataset import DATA  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

VERDICTS = [
    # model, licence, commercial, fine-tune, verdict, note
    ("Stable Audio Open 1.0", "Stability AI Community License (Jul 2024)", "Yes", "Yes", "CHOSEN",
     "Free under US$1M annual revenue; register at stability.ai/community-license before commercial use. "
     "You own outputs. Publishing the LoRA needs the licence copy, a NOTICE file and 'Powered by Stability AI'. "
     "Trained on Freesound CC0/CC-BY/Sampling+ and FMA CC0/CC-BY only. 44.1 kHz stereo, up to 47 s. No vocals."),
    ("Stable Audio Open Small", "Stability AI Community License", "Yes", "Yes", "No (too short)",
     "Same terms. 11 s max and Freesound-only training: too short for 4-bar loops at 122 BPM plus tails."),
    ("Stable Audio 3 Small-music / Medium (May 2026)", "Stability AI Community License + Gemma terms (T5Gemma encoder)",
     "Yes", "Yes", "No (for now)",
     "Longer clips, LoRA-ready base checkpoints, but adds Gemma terms and AudioSparx data; no proven pipeline on the Spark yet. Revisit if SAO 1.0 LoRA falls short."),
    ("ACE-Step v1 3.5B", "Apache-2.0 (code and weights)", "Yes", "Yes", "No (superseded)",
     "Clean licence; superseded by ACE-Step 1.5. Song model, coarse vocals."),
    ("ACE-Step 1.5", "MIT (code and weights)", "Yes", "Yes", "Phase 2 pick",
     "Most permissive licence, LoRA trainer, BPM/key control, sings in 50+ languages. Training data only described as "
     "'licensed + royalty-free + synthetic'. Best candidate for phase 2 female vocal ambience; not a narrator (speech) model."),
    ("HeartMuLa 3B", "Apache-2.0", "Yes", "Yes", "No",
     "48 kHz, sings, but no LoRA tooling published; tokenizer licence unverified."),
    ("MiniMax-Music3", "MiniMax-Music3 Community Licence", "Yes", "Yes", "No",
     "UI credit required in commercial products and AI-disclosure rules; no official fine-tune tooling."),
    ("DiffRhythm 1.2", "Apache-2.0, but VAE is SAO-derived (SAC)", "Yes", "Yes", "No", "Ends up under SAC anyway; no training code."),
    ("YuE v1 / YuE2", "Apache-2.0 (v1) / CC BY-NC 4.0 (YuE2)", "v1 Yes / v2 No", "v1 Yes / v2 No", "No",
     "Full-song vocal model, 24 GB+, no LoRA tooling; YuE2 is non-commercial for companies."),
    ("MusicGen / MAGNeT (AudioCraft)", "CC BY-NC 4.0 weights", "No", "No", "No", "Non-commercial."),
    ("SongBloom / SongGeneration (LeVo)", "Unverifiable (repos 404/401, mirrors disagree)", "No", "No", "No",
     "Licence cannot be confirmed, so it is out."),
]


def mp3_b64(wav):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-ac", "2", "-b:a", "192k", "-f", "mp3", "-"],
                       capture_output=True, check=True)
    return base64.b64encode(r.stdout).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--per-cat", type=int, default=3)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    stats = json.load(open(REPO / "data" / "dataset_stats.json"))
    segs = [json.loads(line) for line in open(DATA / "manifest_train.jsonl")]
    manifest = {}
    import csv
    for r in csv.DictReader(open(REPO / "data" / "manifest.csv")):
        manifest[r["source_id"]] = r
    rng = random.Random(a.seed)
    by = {}
    for s in segs:
        by.setdefault(s["category"], []).append(s)

    e = html.escape
    rows = "".join(
        f"<tr><td><b>{e(m)}</b></td><td>{e(lic)}</td><td>{e(c)}</td><td>{e(ft)}</td>"
        f"<td class='v {('ok' if v in ('CHOSEN', 'Phase 2 pick') else 'no')}'>{e(v)}</td><td>{e(n)}</td></tr>"
        for m, lic, c, ft, v, n in VERDICTS)
    cat_rows = "".join(
        f"<tr><td>{e(c)}</td><td>{d['segments']}</td><td>{d['sources']}</td><td>{d['minutes']}</td>"
        f"<td>{d['at_122_bpm']}</td><td>{int(d['synthetic_share'] * 100)}%</td>"
        f"<td>{e(', '.join(f'{k} {v}' for k, v in d['licences'].items()))}</td></tr>"
        for c, d in stats["per_category"].items())

    cards = []
    for cat in sorted(by):
        pool = by[cat]
        # prefer variety: different sources/packs
        rng.shuffle(pool)
        seen, pick = set(), []
        for s in pool:
            if s["pack"] in seen:
                continue
            seen.add(s["pack"])
            pick.append(s)
            if len(pick) == a.per_cat:
                break
        for s in pool:  # categories with few packs: fill up with other clips
            if len(pick) >= a.per_cat:
                break
            if s not in pick:
                pick.append(s)
        clips = []
        for s in pick:
            src = manifest.get(s["source_id"], {})
            clips.append(
                f"<div class='clip' data-id='{e(s['id'])}'><div class='cap'>{e(s['caption'])}</div>"
                f"<audio controls preload='none' src='data:audio/mpeg;base64,{mp3_b64(s['path'])}'></audio>"
                f"<div class='src'>{s['seconds']} s · {e(src.get('licence', ''))} · "
                f"<a href='{e(src.get('source_url', '').split(' ')[0])}'>{e(src.get('author', ''))}</a></div>"
                f"<div class='g'><button data-g='good'>Good</button><button data-g='ok'>OK</button>"
                f"<button data-g='bad'>Bad</button></div></div>")
        cards.append(f"<h3>{e(cat)}</h3>" + "".join(clips))

    rej = ", ".join(f"{k} {v}" for k, v in stats["rejects"].items())
    page = f"""<!doctype html><html><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Bassforge: base model + training data</title>
<style>
body{{font:15px/1.45 -apple-system,system-ui,sans-serif;margin:0 auto;max-width:860px;padding:14px;background:#0f1115;color:#e8e8ea}}
h1{{font-size:21px}} h2{{font-size:18px;margin-top:26px}} h3{{font-size:16px;margin:22px 0 8px;color:#9fd3ff}}
table{{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow-x:auto}}
td,th{{border-bottom:1px solid #2a2d35;padding:6px;vertical-align:top;text-align:left}}
.v{{font-weight:700;white-space:nowrap}} .ok{{color:#6ee787}} .no{{color:#ff8a80}}
.box{{background:#181b22;border-radius:10px;padding:12px;margin:10px 0}}
.clip{{background:#181b22;border-radius:10px;padding:10px;margin:8px 0}}
.cap{{font-size:13px;color:#cfd3dc;margin-bottom:6px}} .src{{font-size:12px;color:#8a8f9c;margin-top:4px}}
audio{{width:100%}} a{{color:#9fd3ff}}
.g button{{margin:6px 6px 0 0;padding:8px 14px;border-radius:8px;border:1px solid #3a3f4b;background:#22262f;color:#e8e8ea;font-size:14px}}
.g button.on{{background:#2f6fde;border-color:#2f6fde}}
#copy{{padding:10px 16px;border-radius:8px;border:0;background:#2f6fde;color:#fff;font-size:15px}}
</style></head><body>
<h1>Bassforge: base model and training data</h1>
<div class='box'><b>Verdict.</b> Base model: <b>Stable Audio Open 1.0</b> (commercial use and fine-tuning allowed;
free under US$1M revenue after a free registration). Training set: <b>{stats['sources_kept']} licence-safe sources →
{stats['segments']} clips, {stats['hours']} h</b> in {len(stats['per_category'])} categories. Licences used: CC0 and CC-BY only
({e(', '.join(f'{k} {v}' for k, v in stats['per_licence_sources'].items()))} sources); no NC/ND/unknown. Phase 2 vocals: ACE-Step 1.5 (MIT).
<br><br><b>One licence step for Joe:</b> register (free) at stability.ai/community-license before publishing or selling output.</div>

<h2>Listen: what the model will learn from</h2>
<p>{a.per_cat} random training clips per category (24-bit WAV in training; MP3 here for the phone). Grade them, then Copy grades.</p>
{''.join(cards)}
<p><button id='copy'>Copy grades</button> <span id='msg'></span></p>

<h2>Dataset per category</h2>
<table><tr><th>Category</th><th>Clips</th><th>Sources</th><th>Minutes</th><th>At 122 BPM</th><th>Synthetic</th><th>Licences (sources)</th></tr>{cat_rows}</table>
<p>Total {stats['segments']} clips, {stats['hours']} hours. Rejected sources: {e(rej) or 'none'}.
"Synthetic" = Bassforge's own procedural clips (CC0, code in the repo), used where no CC0 recordings exist.</p>

<h2>Base model licence verdicts</h2>
<table><tr><th>Model</th><th>Licence</th><th>Commercial</th><th>Fine-tune</th><th>Verdict</th><th>Notes</th></tr>{rows}</table>
<p style='font-size:12px;color:#8a8f9c'>Licence texts read on Hugging Face / GitHub on 2026-12-06. Not legal advice.</p>
<script>
const K='bassforge-data-grades';const G=JSON.parse(localStorage.getItem(K)||'{{}}');
document.querySelectorAll('.clip').forEach(c=>{{const id=c.dataset.id;
 c.querySelectorAll('button').forEach(b=>{{if(G[id]===b.dataset.g)b.classList.add('on');
  b.onclick=()=>{{G[id]=b.dataset.g;localStorage.setItem(K,JSON.stringify(G));
   c.querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));}};}});}});
document.getElementById('copy').onclick=()=>{{const t=Object.entries(G).map(([k,v])=>k+': '+v).join('\\n')||'no grades yet';
 navigator.clipboard.writeText(t).then(()=>document.getElementById('msg').textContent='Copied '+Object.keys(G).length+' grades',
 ()=>{{prompt('Copy these grades',t)}});}};
</script></body></html>"""
    Path(a.out).write_text(page)
    print(a.out, round(len(page) / 2**20, 2), "MB")


if __name__ == "__main__":
    main()
