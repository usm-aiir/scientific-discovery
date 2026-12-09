# Router model

A ModernBERT classifier. It reads **only the question** and gives a probability to each of 7 routes:

| Route | Sources searched |
|---|---|
| 1–3 | table, figure or text alone |
| 4–6 | two of them |
| 7 | all three |

**How sources are picked:** each source gets a score equal to the sum of the probabilities of the routes that include it.
Every source with a score of at least `router_cutoff` (0.07, set in `pipeline/settings.json`) is searched.
The top source is always searched.

## Files

| File | What it does |
|---|---|
| `train.py` | Trains the model |
| `evaluate.py` | Scores the model on Val or Test, and picks the cutoff |
| `inference.py` | Loads a trained model and routes questions (used by `pipeline/search.py`) |
| `data.py`, `common.py` | Shared code for loading data and route names |

## Data and model (v2)

The model is `model/modernbert_v2` and the data is `data/v2/`. Both come from `python -m pipeline.assets download`.

| Split | Questions | Made from |
|---|---:|---|
| Train | 9,721 | Revised SciDis Train + old router Train (91 old questions removed because they overlap Val/Test) |
| Val | 1,756 | Revised SciDis Val + old router Val |
| Test | 1,000 | Revised SciDis Test |

`data/v2/manifest.json` lists the removed questions and the file checksums.

## Results (revised Test)

*Coverage* = the router searched every source the question needs.

| Setting | Coverage | Sources per question |
|---|---:|---:|
| Search all three | 100% | 3.00 |
| **v2, cutoff 0.07 (used)** | **95.9%** | **2.09** |
| v2, top route only | 79.1% | 1.45 |
| v1, top route only | 43.9% | 1.04 |

We also tried a model with a simple yes/no output for each source (3 seeds).
It was no better (within 1 point of coverage), so we kept the 7-route model.

## Reproduce

Run from `router/`:

```bash
# 1. Train (keeps the epoch with the best Val score; epoch 2 for v2)
python -m router_src.train --train-file data/v2/Train.json --val-file data/v2/Val.json --seed 42

# 2. Pick the cutoff on Val: the highest one that still reaches 95% coverage (gives 0.07)
python -m router_src.evaluate --data-file data/v2/Val.json --checkpoint model/modernbert_v2 \
    --batch-size 64 --choose-cutoff

# 3. Score Test once with that cutoff
python -m router_src.evaluate --split Test --data-file data/v2/Test.json \
    --checkpoint model/modernbert_v2 --batch-size 64 --cutoff 0.07
```

- Without `--cutoff`, the score uses only the top route.
- Each run writes a new folder in `model/` or `results/`.
- These numbers measure routing only, not search quality.

## Ideas to improve

- Get higher coverage with fewer sources (the line between 79% at 1.45 and 96% at 2.09).
- Mixed questions are the hardest: they need all three sources.

## Versions

| Version | Model | Data | Download |
|---|---|---|---|
| **v2 (current)** | `model/modernbert_v2` | `data/v2/` | GitHub release `router-v2` (`python -m pipeline.assets download`) |
| v1 (old) | `model/modernbert` | `data/*.json` (see `data/README.md`) | GitHub release `router-v1` (model); its data is also inside the v2 data download |
