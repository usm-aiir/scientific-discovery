# Table retrieval

Given a question, this finds the tables in our papers that help answer it, then points to the
cells inside them that hold the answer. The router calls it whenever a question needs tables.

## Try it

From the repository folder:

```bash
python -m table_retrieval.search "which model has the best F1 on SQuAD?"
```

It prints the five best tables and the five best cells. It runs on a GPU when there is one
(the second GPU if there are two); to choose, change `device` in `settings.json`.

## How it works

It works in two stages.

**Stage 1, find the tables** (`tables/`):
1. Two searches run side by side: one looks for tables that share words with the question
   (BM25), the other for tables that are close in meaning (BGE-M3).
2. Their two lists are merged into one.
3. A reranker, which reads the question and each table together, reorders the top 10.
   The best 5 tables are kept.

**Stage 2, find the cells** (`cells/`):
1. Every cell of those 5 tables is written as a short text: row label, column headers,
   value and caption.
2. A model we fine-tuned scores each cell text against the question.
3. The best 5 cells are kept, from whichever tables they come from.

A cell id like `r2c3` means row 2, column 3, counting the table's header rows too.

## What's in the folder

| | |
|---|---|
| `search.py` | one question in, tables and cells out (the router uses this) |
| `run_batch.py`, `evaluate.py` | run a file of questions, then score the results |
| `tables/` | Stage 1 |
| `cells/` | Stage 2 |
| `data.py`, `metrics.py` | shared helpers, and the scores |
| `settings.json` | which saved models to load, and how many tables and cells to return |
| `assets.py`, `release.json` | download the saved models |
| `experiments/` | build the index and train the models ([experiments/README.md](experiments/README.md)) |
| `model/` | the saved models (not in git) |
| `tests/` | `python -m pytest table_retrieval/tests` (kept locally, not in git yet) |

## Common tasks

**Get the saved models** (once, on a new machine). This downloads the index and the cell model
into `model/`:

```bash
python -m table_retrieval.assets download
```

The fine-tuned reranker is not in a release yet. Copy
`/mnt/netstore1_home/aubin.mugisha/table_retrieval/reranker_revised_v1/epoch_1` to `model/reranker`.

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
| Cells | 0.607 (MRR@5 0.766) |

- Cell headers are recovered from the paper's HTML when it is available; otherwise they are
  guessed from the table rows. Each cell records how its header was found (`header_recovery`).
