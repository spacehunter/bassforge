#!/usr/bin/env bash
# Three-way batch: the same prompts and seeds rendered by the new LoRA, the previous LoRA and the
# base model, post-processed to Blackbox spec, checked, packed and put on one grading page.
# Usage: scripts/train/make_batch_abc.sh <new lora> <previous lora> <batch name> [prompts.jsonl]
#   e.g. scripts/train/make_batch_abc.sh ~/bassforge-runs/bf_run2/lora_step4000.safetensors \
#          ~/bassforge-runs/bf_run1/lora_step4000.safetensors Batch02 data/prompts_batch02.jsonl
# Output (outside git): ~/bassforge-runs/batches/<batch>/{gen/{new,prev,base},model,review,kits,loopcheck.json,
#   <batch>_grading.html}. The kit holds the new LoRA's clips only (plus the exact test tones).
set -euo pipefail
NEW=$1; PREV=$2; BATCH=$3; PROMPTS=${4:-data/prompts_batch02.jsonl}
PY=${PY:-$HOME/novablaster-sfx/venv/bin/python}
OUT=$HOME/bassforge-runs/batches/$BATCH
TONES=${TONES:-$HOME/bassforge-runs/tones}
PREV_RUN=$(basename "$(dirname "$PREV")")
NEW_RUN=$(basename "$(dirname "$NEW")")
mkdir -p "$OUT"
cd "$(dirname "$0")/../.."
$PY bassforge/train/generate.py --prompts "$PROMPTS" --lora "$NEW" --out "$OUT/gen/new"
$PY bassforge/train/generate.py --prompts "$PROMPTS" --lora "$PREV" --out "$OUT/gen/prev"
$PY bassforge/train/generate.py --prompts "$PROMPTS" --base-only --out "$OUT/gen/base"
rm -rf "$OUT/model" "$OUT/review"
$PY bassforge/train/postprocess.py "$OUT/gen/new" --out "$OUT/model" | tee "$OUT/postprocess_new.log"
$PY bassforge/train/postprocess.py "$OUT/gen/new" "$OUT/gen/prev" "$OUT/gen/base" --prev-run "$PREV_RUN" \
    --out "$OUT/review" > "$OUT/postprocess_review.log"
# automatic loop checks on every kept loop of all three models (drums, bass < 120 Hz, tempo)
$PY -m bassforge.train.loopcheck "$OUT/review/loops" --json "$OUT/loopcheck.json" > "$OUT/loopcheck.log"
[ -d "$TONES" ] || uv run bassforge tones --out "$TONES" -q
rm -rf "$OUT/kits" "$OUT/review_kit"
uv run bassforge kit --tones "$TONES" --model "$OUT/model" --out "$OUT/kits" --name "Bassforge_$BATCH" --split-mb 22
uv run bassforge kit --model "$OUT/review" --out "$OUT/review_kit" --name "${BATCH}_Review"
uv run bassforge page "$OUT/review_kit/${BATCH}_Review" --audio embed \
    --title "Bassforge $BATCH: $NEW_RUN vs $PREV_RUN vs base" \
    --order "Deep house grooves,Deep house basslines,Atmospheric bass,Sub hits,Bass drops" \
    --out "$OUT/${BATCH}_grading.html"
