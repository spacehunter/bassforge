#!/usr/bin/env bash
# Render, post-process, pack and page one batch from a LoRA checkpoint.
# Usage: scripts/train/make_batch.sh <lora.safetensors> <batch name, e.g. Batch01>
# Output (outside git): ~/bassforge-runs/batches/<batch>/{gen,model,review,kits,<batch>_grading.html}
set -euo pipefail
LORA=$1; BATCH=$2
PY=${PY:-$HOME/novablaster-sfx/venv/bin/python}
OUT=$HOME/bassforge-runs/batches/$BATCH
TONES=${TONES:-$HOME/bassforge-runs/tones}
mkdir -p "$OUT"
cd "$(dirname "$0")/../.."
$PY bassforge/train/generate.py --prompts data/prompts_kit.jsonl --lora "$LORA" --out "$OUT/gen/lora"
$PY bassforge/train/generate.py --prompts data/prompts_kit.jsonl --base-only --out "$OUT/gen/base"
# one retry round for clips rejected for missing low end ("sub-heavy" + new seed)
rm -rf "$OUT/model" "$OUT/review"
$PY bassforge/train/postprocess.py "$OUT/gen/lora" --out "$OUT/model" > "$OUT/postprocess_pass1.log"
$PY -m bassforge.train.kit_prompts --retry data/prompts_kit.jsonl "$OUT/model/rejects.json" 1 > "$OUT/retry1.jsonl"
$PY bassforge/train/generate.py --prompts "$OUT/retry1.jsonl" --lora "$LORA" --out "$OUT/gen/lora"
rm -rf "$OUT/model"
$PY bassforge/train/postprocess.py "$OUT/gen/lora" --out "$OUT/model" | tee "$OUT/postprocess_lora.log"
$PY bassforge/train/postprocess.py "$OUT/gen/lora" "$OUT/gen/base" --out "$OUT/review" > "$OUT/postprocess_review.log"
[ -d "$TONES" ] || uv run bassforge tones --out "$TONES" -q
uv run bassforge kit --tones "$TONES" --model "$OUT/model" --out "$OUT/kits" --name "Bassforge_$BATCH" --split-mb 22
uv run bassforge kit --model "$OUT/review" --out "$OUT/review_kit" --name "${BATCH}_Review"
uv run bassforge page "$OUT/review_kit/${BATCH}_Review" --audio embed --title "Bassforge $BATCH: LoRA vs base" \
    --order "Deep house grooves,Deep house basslines,Bass drops,Sub hits,Extreme bass,Powerful bass,Pressure bass,Clean bass,Bass sweeps,Atmospheric bass,Low-frequency content" \
    --out "$OUT/${BATCH}_grading.html"
