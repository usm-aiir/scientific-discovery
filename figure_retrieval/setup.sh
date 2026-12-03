#!/usr/bin/env bash
# Creates (or updates) the conda environment for figure retrieval.
# Usage:  bash setup.sh            -> environment named "colqwen"
#         ENV_NAME=myenv bash setup.sh
set -euo pipefail
ENV_NAME="${ENV_NAME:-colqwen}"
cd "$(dirname "$0")"

if ! command -v conda >/dev/null; then
  echo "conda not found. Load Anaconda first." >&2
  exit 1
fi

if conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
  echo "Updating existing environment '${ENV_NAME}'..."
  conda env update -n "${ENV_NAME}" -f environment.yml --prune
else
  echo "Creating environment '${ENV_NAME}'..."
  conda env create -n "${ENV_NAME}" -f environment.yml
fi

echo "Done. Run:  conda activate ${ENV_NAME}"
