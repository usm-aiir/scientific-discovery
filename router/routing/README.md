# Router model

A ModernBERT classifier. It reads **only the question** and gives a probability to each of 7 routes:

| Route | Sources searched |
|---|---|
| 1–3 | table, figure or text alone |
| 4–6 | two of them |
| 7 | all three |

**How sources are picked:** each source gets a score equal to the sum of the probabilities of the routes that include it.
Every source with a score of at least `router_cutoff` (0.02, set in `router/settings.json`) is searched.
The top source is always searched.

## Files

| File | What it does |
|---|---|
| `train.py` | Trains the model |
| `evaluate.py` | Scores the model on Val or Test, and picks the cutoff |
| `model.py` | Creates, loads, trains and scores the model; `ModernBERTRouter` routes questions (used by `router/search.py`) |
| `data.py` | Loading data, route names, the cutoff rule and the routing scores |

## Data and model (v2)

The model is `model/modernbert_v2` and the data is `data/v2/`. Both come from `python -m router.assets download`.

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
| **v2, cutoff 0.02 (used)** | **98.9%** | **2.43** |
| v2, cutoff 0.07 (old) | 95.9% | 2.09 |
| v2, top route only | 79.1% | 1.45 |
| v1, top route only | 43.9% | 1.04 |

We also tried a model with a simple yes/no output for each source (3 seeds).
It was no better (within 1 point of coverage), so we kept the 7-route model.

## Reproduce

Run from the repository root:

```bash
# 1. Train (keeps the epoch with the best Val score; epoch 2 for v2)
python -m router.routing.train --train-file router/data/v2/Train.json --val-file router/data/v2/Val.json --seed 42

# 2. Cutoff 0.02 was picked on Val: it loses under 1 nDCG@10 point against perfect routing

# 3. Score Test once with that cutoff
python -m router.routing.evaluate --split Test --data-file router/data/v2/Test.json \
    --checkpoint router/model/modernbert_v2 --batch-size 64 --cutoff 0.02
```

- Without `--cutoff`, the score uses only the top route.

## Versions

| Version | Model | Data | Download |
|---|---|---|---|
| **v2 (current)** | `model/modernbert_v2` | `data/v2/` | GitHub release `router-v2` (`python -m router.assets download`) |
| v1 (old) | `model/modernbert` | `data/*.json` (see `data/README.md`) | GitHub release `router-v1` (model); its data is also inside the v2 data download |
