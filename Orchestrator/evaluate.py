"""Run the comparison of baseline and judged evidence."""

import json

from .evaluation.compare_outputs import main


if __name__ == '__main__':
    result = main()
    if json.loads((result / 'summary.json').read_text())['status'] != 'completed':
        raise SystemExit(1)
