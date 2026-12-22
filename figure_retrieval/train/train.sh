#!/usr/bin/env bash
# Fine-tune ColQwen2.5 on the revised Train questions and keep the adapter with the
# best Val nDCG@10. Recipe: 32 questions per step, one same-paper hard negative each,
# 3 epochs, lr 5e-5, 3,000 random distractors in validation, on every visible GPU.
# Test is never used here; score it once at the end with evaluate/run_2x2.sh.
#
#   ./train.sh                                   # -> $NETSTORE/figure_retrieval/colqwen_<time>
#   RUN_NAME=colqwen_lr1e-4 ./train.sh --lr 1e-4 # extra arguments override the recipe
#   CUDA_VISIBLE_DEVICES=0 ./train.sh            # one GPU
# Small GPU? Fewer questions per step, accumulated over several steps:
#   CUDA_VISIBLE_DEVICES=0 ./train.sh --train_batch_size 2 --hard_negatives 2 --grad_accum_steps 8
# Every option: python -m figure_retrieval.train.train --help

set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
source "$HERE/../paths.sh"
cd "$HERE/../.."   # the repository folder, so python -m finds figure_retrieval

RUN_NAME="${RUN_NAME:-colqwen_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="$OUT_ROOT/$RUN_NAME"
NUM_GPUS="${NUM_GPUS:-$(python -c 'import torch; print(torch.cuda.device_count())')}"
[ "$NUM_GPUS" -ge 1 ] || { echo "[ERROR] No GPU found."; exit 1; }

check_paths "$QUERIES/Train_Figure.json" "$QUERIES/Val_Figure.json" \
  "$FIGURE_QRELS_DIR/Train_Figure_qrels.tsv" "$FIGURE_QRELS_DIR/Val_Figure_qrels.tsv" $IMAGE_DIRS
if [ -e "$OUTPUT_DIR" ]; then
  echo "[ERROR] $OUTPUT_DIR already exists. Use RUN_NAME=<new name> so a previous run is not overwritten."
  exit 1
fi
mkdir -p "$OUTPUT_DIR"

echo "Questions : $QUERIES"
echo "Labels    : $FIGURE_QRELS_DIR"
echo "Images    : $IMAGE_DIRS"
echo "Output    : $OUTPUT_DIR"
echo "GPUs      : $NUM_GPUS   HF cache: $HF_HOME"
echo

python -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" -m figure_retrieval.train.train \
  --image_dir $IMAGE_DIRS \
  --train_json "$QUERIES/Train_Figure.json" --train_qrels "$FIGURE_QRELS_DIR/Train_Figure_qrels.tsv" \
  --val_json "$QUERIES/Val_Figure.json" --val_qrels "$FIGURE_QRELS_DIR/Val_Figure_qrels.tsv" \
  --val_distractors 3000 \
  --query_prefix "Query: " \
  --train_batch_size 32 --hard_negatives 1 --image_chunk_size 2 --gradient_checkpointing \
  --epochs 3 --lr 5e-5 \
  --output_dir "$OUTPUT_DIR" \
  "$@" \
  2>&1 | tee "$OUTPUT_DIR/train.log"
