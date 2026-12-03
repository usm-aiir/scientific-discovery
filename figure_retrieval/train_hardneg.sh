#!/usr/bin/env bash
# QLoRA fine-tuning of ColQwen2.5 with same-paper hard negatives on one GPU, using
# the revised questions and labels from paths.sh. For the main multi-GPU recipe use
# train_colqwen.sh.
#   ./train_hardneg.sh
#
# Override settings via environment variables, e.g. if you hit out-of-memory:
#   HARD_NEG=2 BATCH=2 ./train_hardneg.sh
# Any extra arguments are passed straight to train_colqwen_qlora.py:
#   ./train_hardneg.sh --epochs 2

set -euo pipefail

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source "$SCRIPT_DIR/paths.sh"

BATCH="${BATCH:-2}"
HARD_NEG="${HARD_NEG:-2}"
ACCUM="${ACCUM:-8}"
EVAL_EVERY="${EVAL_EVERY:-50}"
OUTPUT_DIR="${OUTPUT_DIR:-$OUT_ROOT/colqwen_hardneg_$(date +%Y%m%d_%H%M%S)}"

# Run on GPU 0 so GPU 1 stays free for the 2x2 retrieval runs.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

check_paths "$QUERIES/Train_Figure.json" "$QUERIES/Val_Figure.json" \
  "$FIGURE_QRELS_DIR/Train_Figure_qrels.tsv" "$FIGURE_QRELS_DIR/Val_Figure_qrels.tsv" $IMAGE_DIRS
if [ -e "$OUTPUT_DIR/best_adapter" ]; then
  echo "[ERROR] $OUTPUT_DIR/best_adapter already exists. Use OUTPUT_DIR=<new name> so you don't overwrite a previous run."
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
echo "Questions: $QUERIES   Labels: $FIGURE_QRELS_DIR"
echo "Training on GPU $CUDA_VISIBLE_DEVICES: batch=$BATCH hard_negatives=$HARD_NEG accum=$ACCUM -> $OUTPUT_DIR"
echo "Each step encodes $((BATCH * (1 + HARD_NEG))) images. Watch nvidia-smi for the first few steps."
echo

python "$SCRIPT_DIR/train_colqwen_qlora.py" \
  --image_dir $IMAGE_DIRS \
  --train_json "$QUERIES/Train_Figure.json" --train_qrels "$FIGURE_QRELS_DIR/Train_Figure_qrels.tsv" \
  --val_json   "$QUERIES/Val_Figure.json"   --val_qrels   "$FIGURE_QRELS_DIR/Val_Figure_qrels.tsv" \
  --train_batch_size "$BATCH" --hard_negatives "$HARD_NEG" --grad_accum_steps "$ACCUM" \
  --gradient_checkpointing --eval_every_steps "$EVAL_EVERY" \
  --output_dir "$OUTPUT_DIR" \
  "$@" \
  2>&1 | tee "$OUTPUT_DIR/train.log"