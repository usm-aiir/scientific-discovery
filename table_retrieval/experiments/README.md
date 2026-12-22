# Table retrieval experiments

The scripts that built the saved table models: the Stage 1 index, the table reranker and the
cell model. Use them to rebuild a model or to test a change before it goes into the live search.

Two rules:

- Tune and choose on **Val**. Add `--split test` (or `--test`) only for final numbers.
- Outputs go under `results/`; existing folders are never overwritten.

## What's in the folder

| | |
|---|---|
| `build_index.py` | build the Stage 1 search index from all tables |
| `evaluate_tables.py` | find and score tables with each search, or both merged |
| `rerank_tables.py`, `train_reranker.py` | score and fine-tune the table reranker |
| `train_cells.py`, `evaluate_cells.py`, `cell_data.py` | train and score the cell model |
| `cell_config.json` | cell model training settings |
| `setup.sh`, `run_all.sh`, `run_tables.sh`, `run_cells.sh` | run every step in order, in a separate environment |

## Stage 1: tables

**Build the index** (once), then **score table search** on Val:

```bash
python -m table_retrieval.experiments.build_index --output results/stage1/index
python -m table_retrieval.experiments.evaluate_tables          # writes results/stage1/val
```

**Rerank** the merged list's top 10, as the live search does, and compare the top 5 before and after:

```bash
D=/mnt/netstore1_home/behrooz.mansouri/SciDis/tableGen/table_query_output_v2
python -m table_retrieval.experiments.rerank_tables --rankings results/stage1/val \
    --queries $D/Val.json --qrels $D/Val_table_qrels.tsv --output results/stage1/val_reranked
```

**Fine-tune the reranker.** The live one reached Val nDCG@5 0.897, against 0.843 before fine-tuning:

```bash
python -m table_retrieval.experiments.train_reranker --output <new folder>
```

## Stage 2: cells

The cell model is trained and scored on the tables a saved Stage 1 run found. To reproduce
the live model, use the reranked run from above:

```bash
python -m table_retrieval.experiments.train_cells --val-stage1-run results/stage1/val_reranked/reranked.run
python -m table_retrieval.experiments.evaluate_cells --checkpoint results/stage2_bge/train \
    --stage1-run results/stage1/val_reranked/reranked.run
```

Without `--checkpoint`, `evaluate_cells` scores the model before fine-tuning, for comparison.

## Run everything

```bash
bash table_retrieval/experiments/setup.sh     # once
bash table_retrieval/experiments/run_all.sh
```

This runs Stage 1 and Stage 2 without the reranker.

## Data

All scripts read `/mnt/netstore1_home/behrooz.mansouri/SciDis/tableGen/table_query_output_v2/`:

| | |
|---|---|
| `Corpus.json` | all tables |
| `Train.json`, `Val.json`, `Test.json` | questions (250 each in Val and Test) |
| `*_table_qrels.tsv` | which tables answer each question |
| `*_matched_cells.tsv` | which cells answer each question |
