# Bassforge training plan

Status (2026-12-06): bf_run1 trained (4000 steps); Batch01 (124 LoRA clips, 37 LoRA|Base A/B pairs) is out for grading by ear.
See section 8 for the run and what is weak.

## 1. Base model: Stable Audio Open 1.0

| Model | Licence | Commercial | Fine-tune | Verdict |
|---|---|---|---|---|
| **Stable Audio Open 1.0** | Stability AI Community License (5 Jul 2024) | Yes | Yes | **Chosen** |
| Stable Audio Open Small | Stability AI Community License | Yes | Yes | No: 11 s max, too short for 4-bar loops + tails |
| Stable Audio 3 Small-music / Medium | SAC + Gemma terms (T5Gemma encoder) | Yes | Yes | No for now: extra terms, no proven pipeline here; revisit if SAO 1.0 falls short |
| ACE-Step v1 3.5B | Apache-2.0 | Yes | Yes | No: superseded by 1.5 |
| ACE-Step 1.5 | MIT | Yes | Yes | **Phase 2 (vocals) pick** |
| HeartMuLa 3B | Apache-2.0 | Yes | Yes | No: no LoRA tooling |
| MiniMax-Music3 | MiniMax-Music3 Community Licence | Yes | Yes | No: UI credit + disclosure rules |
| DiffRhythm 1.2 | Apache-2.0, VAE under SAC | Yes | Yes | No: SAC anyway, no training code |
| YuE v1 / YuE2 | Apache-2.0 / CC BY-NC 4.0 | v1 yes / v2 no | v1 yes / v2 no | No |
| MusicGen / MAGNeT | CC BY-NC 4.0 weights | No | No | No |
| SongBloom / SongGeneration | unverifiable | No | No | No |

Why Stable Audio Open 1.0:
- The licence allows commercial use and fine-tuning (LoRAs are named as allowed derivative works), and the user owns
  the outputs. Conditions: free below US$1M annual revenue; **register (free) at https://stability.ai/community-license
  before commercial use** (Joe's step); if the LoRA itself is ever published, ship the licence, a NOTICE file and
  "Powered by Stability AI". Outputs may not be used to train another foundation model.
- It is the only candidate whose training data is documented and itself licence-clean (Freesound CC0 / CC-BY /
  Sampling+ and Free Music Archive CC0 / CC-BY).
- 44.1 kHz stereo, up to 47 s; good at one-shots, textures and loops; the Nova Blaster pipeline already runs it on
  the Spark at about 4 GB.
- It cannot sing or speak. Phase 2 (female vocal ambience) should use **ACE-Step 1.5** (MIT, built-in LoRA trainer,
  sings). The male narrator needs a separate permissively licensed TTS model; no music model here is a speech model.

The kit is 48 kHz/24-bit: generation stays at 44.1 kHz and the kit exporter resamples to 48 kHz (soxr VHQ).

## 2. What to reuse from Nova Blaster (PR #59, `tools/sfx-lora/`, `~/novablaster-sfx`)

Reuse as-is (copy into `bassforge/train/` in the training task):
- `sfxlib.py`: `load_base` (DiT + T5 in bf16, VAE in fp32), `attach_lora` (stable-audio-tools `add_lora` on every
  `nn.Linear` of the DiT), `save_lora` / `load_lora` (safetensors with `lora_config` metadata), `generate`
  (dpmpp-3m-sde, sigma 0.03..500, 100 steps, cfg 7), `write_wav`.
- `train_lora.py`: latent caching with augmented variants (gain -4..+1 dB, small tape pitch shifts), v-objective
  (cosine schedule), padding mask with `pad_loss_weight`, AdamW (0.9, 0.99, wd 0.01), warmup + cosine LR to 10 %,
  grad clip 1.0, bf16 autocast, `balanced_sampler` (category weight, then sqrt-weighted pack, then clip), periodic
  eval renders.
- Gradient checkpointing: already on. stable-audio-tools' `ContinuousTransformer` defaults to `use_checkpointing=True`,
  which is why run 3 peaked at 4.3 GB.
- The venv recipe: Python 3.12, torch 2.9.1+cu128, stable-audio-tools 0.0.20 installed `--no-deps`.
  `~/novablaster-sfx/venv` can be used directly or cloned.
- Base weights: `~/novablaster-sfx/base/` (model_config.json, LICENSE.md, model.safetensors symlink to
  `~/ComfyUI/models/checkpoints/stable-audio-open-1.0.safetensors`). No new download needed.
- `listen_proxy.py` (flags only silence, clipping, noise and ringing), `spectro.py`, `build_page.py` (A/B page).

Change for Bassforge:
- `WINDOW = 192 * 2048` samples (8.92 s) instead of 128 frames (5.94 s), so a 4-bar loop at 122 BPM (7.87 s) fits
  with its tail. Expect about 6-7 GB at batch 8.
- Pitch-shift augmentation **off for loops** (tempo would move away from 122 BPM) and **±1 semitone at most** for
  tuned one-shots, with the key word in the caption updated or dropped; gain augmentation stays.
- Do not apply the 30 ms fade-out to loop renders; cut loops to exact bar length at export instead.
- `HOME`: `BASSFORGE_DATA` (`~/bassforge-data`), runs under `~/bassforge-data/runs/<name>/`.

## 3. Dataset (built 2026-12-06)

Sources (all CC0 or CC-BY; NC, ND, Sampling+ and unknown licences are never collected):

| Source | Licence | What | Sources kept |
|---|---|---|---|
| Freesound Loop Dataset (FSL10K), Ramires et al., Zenodo 3967852 | per clip: CC0 / CC-BY 3.0 | loops with BPM, tags | 756 |
| WaivOps EDM-HSE, Zenodo 13769544 | CC-BY 4.0 (made for ML training) | house drum loops 120-122 BPM | 300 |
| WaivOps SYN-SE1, Zenodo 13993751 | CC-BY 4.0 (made for ML training) | Studio Electronics SE1 analog bass one-shots | 240 |
| Bassforge procedural (`bassforge/dataset/synth.py`) | CC0 (own work) | 808s, sub hits, drops, sweeps, risers, pressure notes | 510 |

Rejected without download: 1,215 CC-BY-NC and 221 Sampling+ loops of FSL10K, plus everything off-topic.
Internet Archive "public domain" uploads were looked at and **not used**: many are mislabelled commercial DJ mixes.
Freesound's own API needs a key for search and OAuth for original files, so FSL10K (original WAVs, licence per clip)
was used instead.

Per category (from `data/dataset_stats.json`; clips are training segments, sources are original files):

| Category | Clips | Sources | Minutes | At 122 BPM | With key | Synthetic | Licences (sources) |
|---|---|---|---|---|---|---|---|
| atmos_bass | 201 | 118 | 26.1 | 147 | 90 | 0 % | CC0-1.0 51, CC-BY-3.0 67 |
| bass_drop | 124 | 119 | 7.6 | 6 | 0 | 89 % | CC0-1.0 114, CC-BY-3.0 5 |
| bass_oneshot | 240 | 240 | 1.9 | 0 | 240 | 0 % | CC-BY-4.0 240 |
| bass_pressure | 100 | 100 | 6.7 | 0 | 100 | 100 % | CC0-1.0 100 |
| bass_sweep | 155 | 147 | 13.3 | 4 | 80 | 90 % | CC0-1.0 145, CC-BY-3.0 2 |
| bassline | 422 | 317 | 53.5 | 223 | 70 | 0 % | CC0-1.0 141, CC-BY-3.0 176 |
| deep_house_groove | 671 | 603 | 87.1 | 554 | 0 | 0 % | CC0-1.0 132, CC-BY-3.0 171, CC-BY-4.0 300 |
| sub_hit | 159 | 159 | 9.5 | 0 | 159 | 100 % | CC0-1.0 159 |
| **total** | **2072** | **1803** | **205.7** (3.428 h) | | | | |

Rejected sources after download: groove_not_percussive 163, bass_without_low_end 54, clipping 45, pad_too_percussive 25, loop_shorter_than_a_bar 4, graded_bad_by_ear 3, lossy_lowpass_16k 1.

Quality gates (`bassforge/dataset/analysis.py`, `curate.py`): reject < 44.1 kHz, 8-bit / ADPCM, clipping (> 0.1 % of
samples in runs of 3+ at full scale), silence, MP3-style 16 kHz brick-wall, and audio that contradicts its tags
(a "groove" with no percussion, a "bass" loop without low end, a "pad" that is mostly drums). Vocals are screened by
tags only (vocal, voice, female, rap, ...); Joe's grades on the listening page are the real check. Max 25 loops per
Freesound pack/user so no single uploader dominates.

Processing: resample to 44.1 kHz (soxr VHQ), stereo, 24-bit. Loops with a BPM within ±3.5 % of 122 are resampled
tape-style to exactly 122 BPM (≤ 0.6 semitone); others keep their tempo and the caption states it. Loops are cut to
whole bars, 4-bar segments (shorter clean loops tiled to 4 bars, max 3 segments per source). Loops are normalised to
about -14 LUFS, one-shots to -1 dBFS peak. Key: Krumhansl-Schmuckler on CQT chroma, only written when confident; SE1 and
synth clips carry their exact note.

Ear grades: `data/grades.csv` holds Joe's Good / OK / Bad per listened clip. A recorded source graded Bad is left
out of the build (`graded_bad_by_ear`); grades on procedural clips are feedback on the generator. Round 1
(24 clips): 5 Good, 13 OK, 6 Bad. All 3 sub hits were Bad: they were near-pure sine and cut off while still loud. The
generator was rebuilt (kick transient, saturation that lasts through the tail, tails that decay to silence). Round 2
(13 clips from the rebuilt generators): 6 Good, 6 OK, 1 Bad; sub hits went from 0 Good / 3 Bad to 4 Good / 3 OK /
1 Bad (out of 8). The one Bad clip (`syn_808_038`) is excluded. Dataset signed off for training on 2026-12-06.

Synthetic share: `sub_hit`, `bass_pressure`, and about 90 % of `bass_drop` / `bass_sweep` are Bassforge's own
procedural clips, because no CC0 recordings of those exist in the sources. Watch for the LoRA copying their timbre;
lower those category weights first if it does.

Files:
- `~/bassforge-data/clips/<category>/*.wav` and `~/bassforge-data/manifest_train.jsonl`
  (id, path, category, caption, seconds, bars, bpm, key, source_id, pack, kind; the field names `train_lora.py` reads).
- `data/manifest.csv` (git): every source, kept or rejected, with URL, author, licence + link, date fetched, sha256,
  duration, original and training BPM, key, segment count and an example caption.
- `data/CREDITS.md` (git): CC-BY attributions.

## 4. Caption format

`<what it is>, <character words>, [<N> bars], [<BPM> BPM], [key of X | tuned to X], <genre tail>`

- what it is: `drum groove`, `bassline loop`, `atmospheric pad with bass`, `808 bass hit`, `sub bass hit`,
  `analog bass one-shot`, `bass drop`, `bass sweep` / `bass riser`, `sustained pressure bass`.
- character words: from tags (acid, 303, reese, dub, chords, ...), from the generator (clean, distorted, impact,
  rising, resonant, ...), and from the audio (sub-heavy / deep, dark / warm / bright, punchy / dense / sustained,
  wide stereo / mono), with clashes dropped.
- genre tail: `deep house loop`, `house loop`, `minimal loop`, `techno loop`, ... for loops; `bass one-shot`; `bass fx`.

Examples:
- `drum groove, clap, closed hat, kick, open hat, sub-heavy, warm, 4 bars, 122 BPM, house loop`
- `bassline loop, acid, deep, dark, mono, 4 bars, 122 BPM, key of A minor, deep house loop`
- `808 bass hit, sub bass, tuned, clean, long tail, sub-heavy, dark, mono, tuned to G1, bass one-shot`

## 5. Prompts per category

`bassforge/dataset/prompts.py` writes `data/prompts_eval.jsonl` from per-category templates in the caption grammar
above (character-word sets x keys/notes x seeds), so inference uses exactly the training vocabulary. Loops always ask
for `4 bars, 122 BPM` and 7.87 s; one-shots ask for their typical length. The same templates, with more character
words and seeds, generate the kit candidates. Test tones (20/30/40 Hz, sweeps, LFE, speaker tests) are never prompted:
they are generated exactly in code.

## 6. LoRA settings to start from (Nova Blaster run 3, the best run)

```json
{
  "name": "bf_run1",
  "manifest": "~/bassforge-data/manifest_train.jsonl",
  "prompts": "data/prompts_eval.jsonl",
  "rank": 32, "alpha": 32, "lr": 0.0001, "warmup": 100, "steps": 4000, "batch": 8,
  "eval_every": 500, "variants": 3, "pad_loss_weight": 0.2, "include": null, "seed": 1234,
  "sample_by_pack": true,
  "cat_weights": {
    "deep_house_groove": 1.3, "bassline": 1.4, "atmos_bass": 1.0, "sub_hit": 0.8, "bass_oneshot": 0.6,
    "bass_drop": 0.8, "bass_sweep": 0.8, "bass_pressure": 0.6
  }
}
```

Run 3 used 3,500 steps on 982 clips at 1.2 s/step (about 70 min). With about 2,070 clips and the longer window, plan
4,000 steps at roughly 2 s/step: about 2.5 hours. Latent caching (3 variants x about 2,070 clips) takes about 20 minutes
the first time and is reused afterwards.

## 7. Run it (once the GPU is free)

Check first: no other training on the GPU (`nvidia-smi`), and leave the Qwen vLLM server running.

```bash
# data (CPU, already done on 2026-12-06; rerun only to rebuild)
~/bassforge-data/venv/bin/python -I scripts/dataset/fetch_fsl10k.py          # CC0/CC-BY FSL10K loops by HTTP range
#   WaivOps: download syn_se1_id_001_wav.tar.gz + json, and the first 1.2 GB of edm_hse_id_001-004_wav.tar.gz + json
~/bassforge-data/venv/bin/python -I scripts/dataset/render_synth.py
~/bassforge-data/venv/bin/python -I scripts/dataset/build_dataset.py --workers 10

# training (GPU, next task)
source ~/novablaster-sfx/venv/bin/activate
python bassforge/train/train_lora.py --config configs/bf_run1.json   # train_lora.py from Nova with section 2's changes
```

Then render the eval prompts per checkpoint next to the base model (same prompt and seed) and put them on a phone A/B
page with grade buttons. Joe judges by ear; no quality claims from metrics.

## 8. bf_run1 (trained 2026-12-06)

- Code: `bassforge/train/` (port of Nova Blaster's `sfxlib.py` / `train_lora.py` with the section 2 changes),
  config `configs/bf_run1.json` exactly as section 6, except checkpoints every 500 steps and eval renders every 1000.
- Data: exactly the signed-off `~/bassforge-data/manifest_train.jsonl` (2,072 clips, after Joe's round-2 grades).
  A first run on a 2,073-clip snapshot (it still had `syn_808_038`, graded Bad) was discarded and kept only as
  `~/bassforge-runs/bf_run1_2073/`; its cached latents were reused minus that clip's three entries.
- Run: 4000 steps, batch 8, 1.6-2.5 s/step alongside the Qwen vLLM server, peak 4.3 GB, about 2 h 15 min.
  Loss EMA 0.64 -> ~0.53 by step 500, then flat (normal for the v-objective with random timesteps; it says nothing
  about how it sounds). Checkpoints: `~/bassforge-runs/bf_run1/lora_step*.safetensors`.
- Batch01 used step 4000 (the last; no ear-based pick was possible before Joe grades). Steps 500-3500 are kept.
- Generation (`scripts/train/make_batch.sh`): `data/prompts_kit.jsonl`, 11 sections x 12 (+4 for atmos, sweeps,
  low-freq), 100 steps, cfg 7. The first 4 prompts of every section were also rendered on the base model with the
  same prompt and seed: 37 LoRA|Base pairs on the page (a pair is lost when the LoRA clip was rejected).
- Automatic checks (`postprocess.py`, broken clips only): 144 LoRA renders, 33 rejected (32 no low end, 1 late
  start). One retry with "sub-heavy" and a new seed recovered 14 of the 32. Kept: 12 per section, except grooves 11,
  low-frequency 9, atmospheric bass 8. Every kept loop measured 122.0 +- 0.05 BPM before the exact 4-bar cut
  (onset-regression tempo, within 0.01 BPM on click tracks).

What is weak (from the data, before Joe listens):
- Atmospheric bass: 63 % of the training pads have almost nothing below 120 Hz, so 20 of 28 renders had no bass.
- Low-frequency "rumble" and riser prompts: 62 % of the training risers lack low end; most kept clips are drones.
- Pressure / extreme / powerful / clean bass are trained on 100 procedural notes; expect them to sound alike.
Next round: drop or re-caption bass-less pads and risers in the dataset, add real recorded pressure-bass material,
then retrain; pick the checkpoint from Joe's grades.

### Joe's Batch01 grades (2026-12-07, `data/grades_batch01.csv`)

LoRA vs base on the same prompt and seed: LoRA better 20, same 9, base better 6. LoRA keeps 58 of 124; base keeps
23 of 43. Strong (mostly Keep): clean bass 12/12, extreme 9/12, pressure 8/12, powerful 7/12, bass sweeps 7/12
(falling and tuned filter sweeps; every "riser" render rejected), low-frequency drones 7/9. Weak: deep house grooves
0/11 keep, basslines 1/12 (Joe: "a lot of these basslines have drum beats with them"), atmospheric bass 0/8, sub
hits 3/12 (one crackles: distortion baked into the render, the file peaks at -1.1 dBTP), drops 4/12.
Cause of the bassline note: many FSL10K "bassline" loops contain drums. Fix for bf_run2: strip drums from bassline
and atmos training loops (stem separation, e.g. Demucs, MIT) or drop the ones with percussion; drop the riser and
rumble prompts; retrain and grade the loop sections again.

## 9. bf_run2: loop data fixed (2026-12-06)

Aimed at the loops (grooves 0/11, basslines 1/12, atmos 0/8 in Batch01). Everything else in the dataset is unchanged.

**Stem split.** `scripts/dataset/separate_loops.py` ran Demucs 4.0.1 `htdemucs` (GPU, nothing else training;
11 min) over the 1,294 bassline, atmos and groove clips: `~/bassforge-data/stems/<cat>/<id>/{drums,bass,other,vocals}.flac`.
What it showed: 80 of the 422 "bassline" clips are drum loops (drum stem > 60 % of the energy) and about 90 more have
some drums; only about a quarter of the atmos pads have a bass stem worth the name.

**Licence of the Demucs weights.** The Demucs *code* is MIT. The pretrained weights have no stated licence: the
maintainer's README says "The license of the weights is not clear: MusDB contains some data that were only usable
for research purpose" and that the 6-source model "likely means CC-NC-BY". `htdemucs` (used here) was trained on
MUSDB18-HQ + 800 Meta songs. The training clips keep the licence of their source (CC0 / CC-BY), but 159 of the
1,490 round-2 clips contain audio that came out of the Demucs model (`"demucs": true` in
`manifest_train_run2.jsonl`; `via` names Demucs in `data/manifest.csv`). If Joe wants zero exposure,
`build_run2_loops.py --no-separated` rebuilds the set without any Demucs audio (those loops are dropped instead);
Demucs is then only a meter. Open-Unmix and Spleeter were checked too: neither states a commercial licence for its weights.

**New loop set** (`scripts/dataset/build_run2_loops.py`, decisions per clip in `~/bassforge-data/run2_loops_report.json`):

| Category | Round 1 | Round 2 | How |
|---|---|---|---|
| bassline | 422 | 302 | 232 drum-free originals, 70 drums removed. Dropped: 80 drum loops, 13 drum bleed after removal, 2 kick residue, 25 no bass |
| atmos_bass | 201 | 89 | 37 originals with bass, 9 drums removed, 43 bass-less pads layered with a drumless 122 BPM bassline in the same or relative key. Dropped: 81 no bass (no key or tempo to layer), 12 no key match, 11 drums, 8 bleed |
| deep_house_groove | 671 | 321 | 122 BPM four-on-the-floor only (kick on >= 14 of 16 beats from sample 0). 313 drum loops mixed with a drumless bassline (each bassline twice at most), 8 originals that already have one. Dropped: 117 not 122 BPM, 232 not four-on-the-floor |

Why grooves scored 0/11: the round-1 "grooves" were drum-only loops (300 WaivOps house drum renders + FSL10K drum
loops at many tempos, captioned "drum groove, kick, closed hat ...") and the prompts asked for exactly that. A deep
house groove for the Blackbox needs the kick on every beat and a bassline; round 2 trains and prompts that:
`deep house groove, four-on-the-floor kick, bassline, <hats/claps>, <character>, 4 bars, 122 BPM, [key of X], deep house loop`.
Basslines are captioned `bassline loop, solo bass, ...`. Riser and rumble prompts are gone from
`kit_prompts.py` (the riser training clips stay; only the prompts that failed are dropped).

Licence rows: one `bassforge_derived` row per derived clip in `data/manifest.csv` ("derived from <source> (<url>)",
author and licence of every parent; a mix of a CC-BY-4.0 drum loop and a CC0 bassline is "CC-BY-4.0 + CC0-1.0").

**Run** `configs/bf_run2.json`: bf_run1 settings on `manifest_train_run2.jsonl` (1,490 clips); category weights
grooves 1.4, basslines 1.4, atmos 1.0 (89 clips), sweeps 0.7; eval renders every 2,000 steps from
`data/prompts_eval_run2.jsonl`.

Trained 2026-12-06: 4,000 steps in 1 h 55 min (1.64 s/step, peak 4.5 GB, beside the Qwen vLLM server); loss EMA
0.55 -> 0.52, flat as in run 1. Checkpoints `~/bassforge-runs/bf_run2/lora_step*.safetensors`; Batch02 uses step 4000
(step 2000 was tried on the bassline/atmos prompts: fewer clips with low end, 14 kept of 24 vs 17).

### Batch02: bf_run2 | bf_run1 | base (`scripts/train/make_batch_abc.sh`, `data/prompts_batch02.jsonl`)

52 prompts (grooves, basslines, atmos 12 each; sub hits, drops 8 each), each rendered by all three models with the same
seed. Bassline prompts carry "sub-heavy": without it 3 of 12 bf_run2 basslines had no low end; with it 1 of 12
(the same prompt goes to all three models). bf_run2 kept 45 of 52 after the broken-clip checks; the kit
(`Bassforge_Batch02_bf_run2`, 4 zip parts) holds only those.

Automatic loop checks (`scripts/train/check_loops.py`; measurements, not quality). A prompt passes when its clip was
kept and: basslines/atmos = Demucs drum stem < 5 % of the energy, >= 20 % of the energy below 120 Hz, and the tempo
holds (bars 3-4 line up with bars 1-2 at exactly 2 bars of 122 BPM, within 12 ms); grooves = a bassline is there
(Demucs bass stem > 10 %) and the tempo holds.

| Section (12 prompts) | bf_run2 | bf_run1 | base | Note |
|---|---|---|---|---|
| Basslines | **9** | 3 | 5 | run1 basslines have drums (median drum share 24 %); run2 0 % |
| Grooves | **10** | 0 | 8 | run1 grooves are drums only (drum share 100 %); run2 median 38 % drums, the rest bass and music |
| Atmospheric bass | 1 | **4** | 1 | **not better**: 5 of 12 run2 renders have no low end, kept ones are thin (median 19 % below 120 Hz) |

Every kept loop of every model measured 122.0 +- 0.1 BPM before the cut. Where bars 3-4 repeat bars 1-2 closely
enough to measure, drift over 2 bars is at most 9 ms, except one run2 bassline (17.6 ms); 8 loops (2 run2 atmos,
6 base) don't repeat enough to tell. Sub hits and drops have no loop checks: Joe's ear decides.

Atmospheric bass is the open problem: only 46 of the 201 round-1 pads really have bass, and the 43 layered pads did not
teach the model to put bass under a pad. Next step for it is not another LoRA round: build atmos loops in code by
layering a kept bf_run2 bassline under a pad in the same key, or drop the category.
