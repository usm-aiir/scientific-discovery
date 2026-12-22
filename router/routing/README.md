# Router model

The model that decides which sources to search for a question. It reads only the question.

## How it works

The model (ModernBERT) picks between 7 routes, one for each combination of sources:

| Route | Sources searched |
|---|---|
| 1–3 | table, figure or text alone |
| 4–6 | two of them |
| 7 | all three |

It gives each route a probability. A source's score is the total probability of the routes
that include it, and every source scoring at least 0.02 is searched (the best source always
is). The cutoff is set in `router/settings.json`.

A question can have more than one right route: if its answer is in both a table and a figure,
either one is enough.

## What's in the folder

| | |
|---|---|
| `model.py` | the model; `ModernBERTRouter` is what `router/search.py` uses |
| `data.py` | the routes, reading the data, the cutoff rule and the scores |
| `train.py`, `evaluate.py` | training and scoring |

## Common tasks

**Train a model.** It keeps the epoch with the best Val score and saves it under `router/model/`:

```bash
python -m router.routing.train --train-file router/data/v2/Train.json --val-file router/data/v2/Val.json --seed 42
```

**Score a model on Val** at the live cutoff:

```bash
python -m router.routing.evaluate --split Val --data-file router/data/v2/Val.json \
    --checkpoint router/model/modernbert_v2 --cutoff 0.02
```

`--choose-cutoff` instead tries several cutoffs on Val and picks one.

## Data

The live model is `router/model/modernbert_v2`, trained on `router/data/v2/`. Both come from
`python -m router.assets download`.

| Split | Questions | Made from |
|---|---:|---|
| Train | 9,721 | revised SciDis Train + the older router data |
| Val | 1,756 | revised SciDis Val + the older router data |
| Test | 1,000 | revised SciDis Test |

91 older questions that overlapped with Val or Test were removed from Train; they are listed
in `data/v2/manifest.json`.

## Current status

On Test, how often the chosen sources included everything the question needs:

| Setting | Questions covered | Sources searched |
|---|---:|---:|
| Search all three | 100% | 3.00 |
| **Live model, cutoff 0.02** | **98.9%** | **2.43** |
| Live model, best route only | 79.1% | 1.45 |
| Old model (v1), best route only | 43.9% | 1.04 |

We also tried a model that answers yes or no for each source separately. It was no better,
so we kept the 7-route model.
