# bassforge

Deep house, bass-test and subwoofer samples for the **1010music Blackbox**, triggered over
MIDI from a Squarp Hapax. Bassforge has two halves:

| Half | What | Where |
|------|------|-------|
| Exact (this repo, now) | Test tones, sweeps, LFE/speaker tests, 122 BPM bass-test grooves, generated in code (numpy) | `bassforge/tones/` |
| AI (next) | Stable Audio Open LoRA (bf16, gradient checkpointing, Nova Blaster SFX approach) for deep house loops, drops, sweeps, pressure bass, sub hits | `bassforge/dataset/`, `scripts/dataset/` (dataset task), then training |
| Delivery | Blackbox kit packer + phone grading page | `bassforge/kit/`, `bassforge/page/` |

Test tones are **never** made by the model. Vocals (female ambience, male narrator) are phase 2.

## Pipeline

```
bassforge tones  ->  out/tones/<group>/*.wav + index.json        (exact, CPU only)
model output     ->  <dir>/<category>/*.wav (+ optional manifest.csv with licences)
bassforge kit    ->  kits/<Kit>/<NN_Category>/*.wav + manifest.csv + README.txt + zip
bassforge page   ->  one HTML grading page per batch (Keep/Maybe/Reject, 1-5, notes, Export JSON)
Joe grades by ear on his phone -> grades JSON -> next training / selection round
```

## Install and run

```bash
uv sync --extra dev          # numpy, scipy, soundfile (+ pytest)
uv run pytest                # exactness checks
uv run bassforge tones --out ~/bassforge/out/tones
uv run bassforge kit --tones ~/bassforge/out/tones --model ~/bassforge/out/model_batch01 \
    --model-licence "CC0-1.0 ..." --out ~/bassforge/out/kits --name Bassforge_Batch01 [--split-mb 22]
uv run bassforge page ~/bassforge/out/kits/Bassforge_Batch01 --out ~/bassforge/out/pages/batch01.html
```

Generated audio, weights, `data/`, `out/`, `kits/` and zips are git-ignored. Nothing audio goes in git.

## The test-tone set (`bassforge tones`, 59 files, 14 min)

All 48 kHz / 24-bit PCM WAV. True peak (4x oversampled) at most -1 dBTP (the set's loudest is
-2.9 dBTP), zero DC, every file starts and ends on a zero sample.

| Group -> kit folder | Files |
|---|---|
| sines -> `07_TestTones` | `Sine{20,25,30,35,40,50,60,80}Hz_{2s,30s}`: -6 dBFS peak, phase-0 start, whole number of cycles (loops seamlessly), 10 ms raised-cosine fades, 30 s versions carry a whole-file loop point |
| infra -> `06_LowFreq_Infra` | `Infra{10,15}Hz_{2s,30s}`: same, labelled INFRASONIC |
| sweeps -> `07_TestTones` | `SweepUp_20-200Hz`, `SweepUp_10-120Hz`, `SweepUp_20-20kHz`, `SweepDn_200-20Hz`, `SweepDn_120-10Hz`, each `_10s` and `_30s`: exponential (log) sweeps |
| lfe -> `08_SpeakerTest` | `LFE_Pink20-120_m20dB`: pink noise band-limited 20-120 Hz (8th-order Butterworth), -20 dBFS RMS, circular so it loops without a seam. `LFE_Check40Hz`: 40 Hz, 1 s on / 0.5 s off |
| speaker -> `08_SpeakerTest` | `Pink_Full_m20dB` (20 Hz-20 kHz, -20 dBFS RMS); `ChanID_LRC` / `_L` / `_R` / `_C` (stereo 500 Hz beeps: 1 = left, 2 = right, 3 = centre; no speech); `Phase_InOut_Pink`, `Phase_In_Pink`, `Phase_Out_Pink`, `Phase_InOut_50Hz` (polarity); `Excursion_20-60Hz` (6.5-cycle Hann bursts, CEA-2010 style, 20-60 Hz, each at -24/-18/-12/-6/-3 dBFS peak); `Ref_1kHz_m20dB` |
| grooves -> `09_BassTest_Loops` | `BT_{Sub40,Sub30,KickSub,Pump30}_122bpm_{1,2,4,8}bar`: sine sub pulses on the beat, a pitch-drop kick with 40 Hz offbeat sub, and a 30 Hz sidechain-pump shape |

RMS levels are plain `20*log10(rms)` (0 dB = full-scale square), the usual convention for
-20 dBFS calibration noise. On an AES17 meter the 1 kHz reference reads -16.99 dBFS peak / -20 RMS.

**Bar-exact loops.** At 122 BPM a bar is 4*60/122 s = 94426.23 samples, not a whole number.
Loop length is `round(bars * 48000 * 240 / 122)`: 94426, 188852, 377705 and 755410 samples for
1/2/4/8 bars, so the error stays under half a sample and never accumulates. Beats sit at
`round(k * 48000 * 60 / 122)`.

### What the tests check (`tests/`)

Sample rate 48 kHz, PCM_24, 1-2 channels; Blackbox-safe names; true peak <= -1 dBTP; DC < 1e-4;
first/last sample zero; sine frequency from a zero-padded FFT within 0.1 Hz; whole-cycle sine
lengths; smpl loop points; log-sweep instantaneous frequency within 2 %; noise RMS within 0.25 dB
and >98 % of energy in band; bar loops sample-exact; groove onsets exactly on the beat;
channel-ID and polarity channel content; no clicks (energy above 2 kHz under -90 dBFS for bass
tones and across the loop seam, -80 dBFS for groove onsets; the detector itself is tested on a
0.2 % step); kit tree, names, licences, zip parts; grading page embed and file modes.

## Kit packer (`bassforge kit`)

Folders (one level under the kit root):

```
01_DeepHouse_Loops  02_BassDrops  03_BassSweeps  04_Bass_Pressure  05_SubHits
06_LowFreq_Infra    07_TestTones  08_SpeakerTest  09_BassTest_Loops
```

Model output: pass `--model <dir>` with one sub-folder per category. Folder names are matched
loosely (`deephouse_loops`, `loops`, `02_BassDrops`, `bass drops`, `atmospheric` -> pressure,
...); unknown folders are skipped with a warning. Each clip is resampled to 48 kHz, written as
24-bit, DC-removed, given 1/5 ms edge fades and scaled down to <= -1 dBTP if needed. Loop
categories are cut to the largest power-of-two number of whole bars at 122 BPM (sample-exact),
named `DH_<name>_122bpm_4bar.wav` and given a loop point. Names become ASCII `[A-Za-z0-9_-]`,
at most 40 characters, with a category prefix. `manifest.csv` lists `file, category, source
(code/model), licence, seconds, channels, description, origin`; per-clip licences come from a
`manifest.csv` / `sources.csv` (`file,licence`) in the model folder, else `--model-licence`.
`--split-mb 22` writes standalone zip parts that all unpack into the same tree (harness
attachments are capped at 25 MB).

On the card: copy the kit folder (e.g. `Bassforge_TestTones/`) to the root of the microSD card
and browse to it from a pad's WAV selection screen.

### What the Blackbox manual says (and what we do)

Source: *Blackbox 3.0 User Manual*, 1010music, 2023-05-04
(<https://1010music.com/wp-content/uploads/2023/05/Blackbox-User-Manual-3.0-2023-05-04a.pdf>),
and the product page <https://1010music.com/product/blackbox>.

| Manual | Bassforge |
|---|---|
| p. 60: "It supports 1 or 2 channel files with 16, 24 or 32 bit resolution at any sample rate. 48kHz is the preferred sample rate." | Always 48 kHz / 24-bit, 1 or 2 channels |
| p. 60: names "may use Alpha Numeric Characters (A-Z, 0-9) and some special characters"; NOT allowed: `" / \ ? * < > : \|`; "File names must be less than 256 characters, including the path name. Files that do not conform ... will not be recognized" | `[A-Za-z0-9_-]` only, stem <= 40 chars, SD path capped at 120 chars (tested) |
| p. 59: "The blackbox supports organizing WAV files into folders and sub-folders. You can create your own folder structure on the microSD card." No depth or files-per-folder limit is stated. | Kit root + one category level. Largest folder has 26 files |
| p. 23: the file browser lists "directories at the top of the list followed by the individual files in alphabetical order" | Numbered folder prefixes (`01_`...) keep categories in order; names group by type (`Sine..`, `Sweep..`) |
| p. 32: Loop Start/End "is read from the WAV file when sample is loaded"; Root Note "will load from the WAV file if available"; None = middle C | Loops and sustained tones carry a RIFF `smpl` chunk: one loop over the whole file, unity note 60 (middle C), so a C from the Hapax plays the tone at its exact frequency |
| Product page: streaming "with a max sample size of 4 GB" | Largest file is 4.3 MB |
| The manual doesn't say how many characters of a name fit on screen or whether BPM is read from names | Short names, BPM and bar count in loop names (`_122bpm_4bar`) |

## Grading page (`bassforge page`)

One self-contained, phone-friendly HTML page per batch: a loud-material / infrasonic warning,
category sections and chips, an inline player per clip (with a Loop toggle; starting one stops
the others), Keep / Maybe / Reject, a 1-5 ear score and a note, all saved in `localStorage` per
batch. **Export JSON** downloads `grades_<batch>.json`, copies it and shows it in a box (for
iOS). `--audio embed` puts 128 kbps MP3 previews (ffmpeg) inside the page, so a single file
works as an attachment and offline on a phone; `--audio files` points at the WAVs next to the
page; `auto` (default) embeds when the page stays under `--max-mb` (24). The test-tone page is
18 MB with every clip embedded.

## Layout

```
bassforge/
  __init__.py      constants (48 kHz, PCM_24, 122 BPM)
  audio.py         WAV I/O, true peak, fades, DC removal, smpl loop chunk
  cli.py           `bassforge` (tones / kit / page); auto-loads bassforge.dataset.cli etc.
  tones/           synth.py (generators), catalog.py (the tone set)
  kit/             categories.py, packer.py
  page/            builder.py, template.py
tests/             pytest suite
scripts/           helper scripts (scripts/dataset/ belongs to the dataset task)
```

Other packages add CLI sub-commands without touching `cli.py`: if `bassforge/dataset/cli.py`
(or `train/cli.py`, `generate/cli.py`) exists and defines `register(subparsers)`, it is loaded.

## Training data

Licence-safe dataset tooling lives in `bassforge/dataset/` and `scripts/dataset/`; audio stays in
`~/bassforge-data` on the Spark, never in git. Every source with its licence and sha256 is in
`data/manifest.csv`, CC-BY credits in `data/CREDITS.md`, Joe's ear grades in `data/grades.csv`.
The plan and the commands are in `docs/training-plan.md`.

## Rules

* Base model and every training clip must allow commercial use and ML training (CC0 or
  equivalent); every source is recorded. No weights or audio in git.
* No paid APIs over $5. Never stop other GPU jobs or the Qwen vLLM server.
* Quality is judged by ear on the grading page, never claimed from metrics.
