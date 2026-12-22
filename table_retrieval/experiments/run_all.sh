#!/usr/bin/env bash
# Run both stages in order; stop immediately if either stage fails.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "$script_dir/run_tables.sh"
bash "$script_dir/run_cells.sh"
