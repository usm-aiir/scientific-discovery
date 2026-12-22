# Table retrieval experiments

The scripts that built the saved table models: the search index and the table reranker. Use them to rebuild a model or to test a change before it goes into the live search.

Two rules:

- Tune and choose on **Val**. Add `--split test` (or `--test`) only for final numbers.
- Outputs go under `results/`; existing folders are never overwritten.

## What's in the folder

| | |
|---|---|
| `build_index.py` | build the search index from all tables |
| `evaluate_tables.py` | find and score tables with each search, or both merged |
| `rerank_tables.py`, `train_reranker.py` | score and fine-tune the table reranker |
| `setup.sh`, `run_tables.sh` | build the index and score it, in a separate environment |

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

## Run everything

```bash
bash table_retrieval/experiments/setup.sh     # once
bash table_retrieval/experiments/run_tables.sh
```

This builds the index and scores it on Val and Test, without the reranker.

## Data

All scripts read `/mnt/netstore1_home/behrooz.mansouri/SciDis/tableGen/table_query_output_v2/`:

| | |
|---|---|
| `Corpus.json` | all tables |
| `Train.json`, `Val.json`, `Test.json` | questions (250 each in Val and Test) |
| `*_table_qrels.tsv` | which tables answer each question |
