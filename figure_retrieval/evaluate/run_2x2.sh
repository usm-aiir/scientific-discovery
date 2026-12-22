#!/usr/bin/env bash
# Scores the base and fine-tuned models, each in bf16 and 4-bit, with the same
# scan, questions and labels, then prints nDCG@10 for each.
#
#   base / bf16      base / 4-bit
#   tuned / bf16     tuned / 4-bit
#
# Data and output locations come from paths.sh (revised questions, F_-prefixed labels,
# Behrooz's three image folders). Scores Val by default; use SPLIT=Test only for the
# final comparison.
#   ADAPTER=$NETSTORE/figure_retrieval/<run>/best_adapter ./run_2x2.sh
# Run only some of the four runs (any of: base_bf16 finetuned_bf16 base_4bit finetuned_4bit):
#   RUNS="base_bf16 base_4bit" ./run_2x2.sh
#
# Save each run's image vectors (for later questions and the live search) with
#   SAVE_EMBEDDINGS_DIR=$NETSTORE/figure_retrieval/<run>_vectors  (one sub-folder per run; ~52 GB each)
# Compare the runs afterwards with: python -m figure_retrieval.evaluate.compare --split $SPLIT
#
# Note: each run scans the full image corpus, so this is four full scans.

set -euo pipefail

HERE="$(dirname "$(readlink -f "$0")")"
source "$HERE/../paths.sh"
cd "$HERE/../.."   # the repository folder, so python -m finds figure_retrieval

SPLIT="${SPLIT:-Val}"
QUERY_JSON="${QUERY_JSON:-$QUERIES/${SPLIT}_Figure.json}"
QRELS="${QRELS:-$FIGURE_QRELS_DIR/${SPLIT}_Figure_qrels.tsv}"
ADAPTER="${ADAPTER:-}"
OUT_DIR="${OUT_DIR:-$OUT_ROOT/runs_2x2_${SPLIT}}"
RUNS="${RUNS:-base_bf16 finetuned_bf16 base_4bit finetuned_4bit}"
SAVE_EMBEDDINGS_DIR="${SAVE_EMBEDDINGS_DIR:-}"

# Run on GPU 1 so GPU 0 stays free for training.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

# Fail early with a clear message if something is missing.
check_paths "$QUERY_JSON" "$QRELS" $IMAGE_DIRS
if [[ " $RUNS " == *" finetuned_"* ]]; then
  [ -n "$ADAPTER" ] || { echo "[ERROR] Set ADAPTER=<run folder>/best_adapter for the fine-tuned runs."; exit 1; }
  check_paths "$ADAPTER"
fi

echo "Queries     : $QUERY_JSON"
echo "Qrels       : $QRELS"
echo "Images      : $IMAGE_DIRS"
echo "Adapter     : $ADAPTER"
echo "Runs        : $RUNS"
echo "Save vectors: ${SAVE_EMBEDDINGS_DIR:-no}"
echo "GPU         : CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "HF cache    : $HF_HOME"
echo

mkdir -p "$OUT_DIR"

for run in $RUNS; do
  case "$run" in
    base_bf16)      FLAGS=() ;;
    base_4bit)      FLAGS=(--quantize_inference) ;;
    finetuned_bf16) FLAGS=(--lora_adapter "$ADAPTER") ;;
    finetuned_4bit) FLAGS=(--lora_adapter "$ADAPTER" --quantize_inference) ;;
    *) echo "[ERROR] Unknown run '$run' (use base_bf16, finetuned_bf16, base_4bit, finetuned_4bit)"; exit 1 ;;
  esac
  if [ -n "$SAVE_EMBEDDINGS_DIR" ]; then FLAGS+=(--save_embeddings "$SAVE_EMBEDDINGS_DIR/$run"); fi
  echo "=== $run ==="
  # Re-running resumes automatically from this run's checkpoint, if one exists.
  python -m figure_retrieval.evaluate.scan \
    --query_json "$QUERY_JSON" --image_dir $IMAGE_DIRS --qrels "$QRELS" \
    "${FLAGS[@]}" \
    --output "$OUT_DIR/${run}.trec" \
    2>&1 | tee -a "$OUT_DIR/${run}.log"
done

echo
echo "===== nDCG@10 summary ($OUT_DIR) ====="
for run in $RUNS; do
  score=$(grep "ndcg@10:" "$OUT_DIR/$run.log" 2>/dev/null | tail -1 | awk '{print $2}' || true)
  echo "$run: ${score:-n/a}"
done
echo
echo "Also check each log for '[COVERAGE]', '[ADAPTERS]' and the 'Scan summary' section."