# Table retrieval

Given a question, this finds the tables in our papers that help answer it. The router calls it
whenever a question needs tables, and passes the whole tables on.

## Try it

From the repository folder:

```bash
python -m table_retrieval.search "which model has the best F1 on SQuAD?"
```

It prints the five best tables. It runs on a GPU when there is one
(the second GPU if there are two); to choose, change `device` in `settings.json`.

## How it works

1. Two searches run side by side: one looks for tables that share words with the question
   (BM25), the other for tables that are close in meaning (BGE-M3).
2. Their two lists are merged into one.
3. A reranker, which reads the question and each table together, reorders the top 10.
   The best 5 tables are kept.

When the paper's HTML page is available, the router also adds each column's full header,
such as "nuScenes > 25%", from `tables/headers.py`.

## What's in the folder

| | |
|---|---|
| `search.py` | one question in, tables out (the router uses this) |
| `run_batch.py`, `evaluate.py` | run a file of questions, then score the results |
| `tables/` | the two searches, the reranker, and the column headers |
| `data.py`, `metrics.py` | shared helpers, and the scores |
| `settings.json` | which saved models to load, and how many tables to return |
| `assets.py`, `release.json`, `reranker_release.json` | download the saved models |
| `experiments/` | build the index and train the models ([experiments/README.md](experiments/README.md)) |
| `model/` | the saved models (not in git) |
| `tests/` | `python -m pytest table_retrieval/tests` (kept locally, not in git yet) |

## Common tasks

**Get the saved models** (once, on a new machine). This downloads the index and the reranker into
`model/`, and skips any that are already there:

```bash
python -m table_retrieval.assets download
```

**Run and score a file of questions.** Each run makes a new folder under `results/`, and
`evaluate` scores the newest one:

```bash
python -m table_retrieval.run_batch --input /mnt/netstore1_home/behrooz.mansouri/SciDis/tableGen/table_query_output_v2/Val.json
python -m table_retrieval.evaluate
```

## Data and outputs

| | Where |
|---|---|
| Tables, questions, labels | `/mnt/netstore1_home/behrooz.mansouri/SciDis/tableGen/table_query_output_v2/` |
| Saved models | `table_retrieval/model/` |
| Runs | `results/table_retrieval_<time>/` |

The saved index was built from this exact table file, so the two must stay matched.

## Current status

On Val (250 questions):

| | nDCG@5 |
|---|---|
| Tables | 0.902 |
