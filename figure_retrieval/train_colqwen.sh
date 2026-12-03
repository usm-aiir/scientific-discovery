#!/usr/bin/env bash
# Fine-tune ColQwen2.5 on the revised Train questions and keep the adapter with the
# best Val nDCG@10. Same recipe as Behrooz's FigSearch/run_pipeline.sh (global batch 32,
# one same-paper hard negative, 3 epochs, lr 5e-5, 3,000 Val distractors), on every
# visible GPU. Test is not touched; score it once at the end with run_2_2.sh.
#
#   ./train_colqwen.sh                        # -> $NETSTORE/figure_retrieval/colqwen_<time>
#   RUN_NAME=colqwen_lr1e-4 ./train_colqwen.sh --lr 1e-4
#   CUDA_VISIBLE_DEVICES=0 ./train_colqwen.sh # one GPU
# Extra arguments go straight to train_colqwen_qlora.py and override the recipe.

set -euo pipefail
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source "$SCRIPT_DIR/paths.sh"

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

python -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" \
  "$SCRIPT_DIR/train_colqwen_qlora.py" \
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
