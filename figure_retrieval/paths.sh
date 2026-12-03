# Shared data and output locations for the figure shell scripts (sourced, not run).
# Set any of these variables before running a script to override it.

# Netstore location differs between machines: ~/netstore1 on some (e.g. ant),
# /mnt/netstore1_home/<user> on others (e.g. turing). Use whichever exists.
if [ -z "${NETSTORE:-}" ]; then
  for cand in "$HOME/netstore1" "/mnt/netstore1_home/$(id -un)"; do
    if [ -d "$cand" ]; then NETSTORE="$cand"; break; fi
  done
fi
[ -n "${NETSTORE:-}" ] || { echo "[ERROR] Could not find the netstore (tried ~/netstore1 and /mnt/netstore1_home/$(id -un)). Set NETSTORE=/path/to/it."; exit 1; }

SCIDIS="${SCIDIS_ROOT:-/mnt/netstore1_home/behrooz.mansouri/SciDis}"
# Revised questions: the figureGen questions and splits with human-revised wording.
QUERIES="${SCIDIS_QUERIES:-$SCIDIS/SciDis_Queries_Revised}"
# Original whole-figure labels with the revised F_ ids (written by prepare_revised_qrels.py).
FIGURE_QRELS_DIR="${FIGURE_QRELS_DIR:-$NETSTORE/scidis_revised/figure}"
# Space-separated; all folders are indexed into one corpus.
IMAGE_DIRS="${IMAGE_DIRS:-$SCIDIS/25_03/figures/images $SCIDIS/25_04/figures/images $SCIDIS/25_05/figures/images}"
OUT_ROOT="${FIGURE_OUT_ROOT:-$NETSTORE/figure_retrieval}"

# Model downloads go to the netstore, not the (small) local home disk.
export HF_HOME="${HF_HOME:-$NETSTORE/HF}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

check_paths() {
  # Stop early with a clear message if a file or folder is missing.
  local path
  for path in "$@"; do
    [ -e "$path" ] || { echo "[ERROR] Not found: $path"; exit 1; }
  done
}
