# Table retrieval experiments

Build the Stage 1 index, score table search, and train and score the reranker and the cell model.
Run everything from the repository root. All commands read Behrooz's dataset by default:

```text
/mnt/netstore1_home/behrooz.mansouri/SciDis/tableGen/table_query_output_v2/
  Corpus.json                        the tables
  Train.json, Val.json, Test.json    questions (250 each for Val and Test)
  {Split}_table_qrels.tsv            table labels (Test files end in .INSTRUCTOR_ONLY.tsv)
  {Split}_matched_cells.tsv          cell labels
```

Use Val for tuning and model choice. Score Test only for final numbers.
Outputs go under the repository's `results/` folder; existing output folders are never overwritten.

## Files

| File | What it does |
|---|---|
| `build_index.py` | Build the BM25 and BGE-M3 index from `Corpus.json` (2,048-token table text). |
| `evaluate_tables.py` | Rank tables for Val or Test with `bm25`, `bge` or `fusion`, save `.run` files and `metrics.json`. |
| `rerank_tables.py` | Rerank a saved fusion top 10 and compare top 5 before and after. |
| `train_reranker.py` | Fine-tune the table reranker on the revised table questions (see its docstring). |
| `cell_data.py` | Load questions, cell labels and Stage 1 tables; make training pairs. |
| `train_cells.py` | Fine-tune the BGE-M3 cell model; settings in `cell_config.json`. |
| `evaluate_cells.py` | Score a cell model on the tables of a saved Stage 1 run. |
| `setup.sh`, `run_all.sh`, `run_tables.sh`, `run_cells.sh` | Make a separate venv and run every step in order. |

## Stage 1: tables

```bash
python -m table_retrieval.experiments.build_index            # once -> results/stage1/index
python -m table_retrieval.experiments.evaluate_tables        # Val  -> results/stage1/val
python -m table_retrieval.experiments.evaluate_tables --split test
```

Each retriever keeps 100 candidates; fusion uses reciprocal-rank fusion with constant 60.
Precision, recall and nDCG use the top 10 (`--k`); MRR uses the whole saved ranking.
Questions with no relevant table are left out of the averages and listed.
To rescore saved rankings without loading models, add `--rankings results/stage1/val --output <new folder>`.

Rerank a saved fusion run (the live system reranks the fusion top 10 and keeps 5):

```bash
D=/mnt/netstore1_home/behrooz.mansouri/SciDis/tableGen/table_query_output_v2
python -m table_retrieval.experiments.rerank_tables \
  --rankings results/stage1/val --queries $D/Val.json \
  --qrels $D/Val_table_qrels.tsv --output results/stage1/val_reranked
```

Fine-tune the reranker (the live one is `model/reranker`; Val nDCG@5 0.897 vs 0.843 for the pretrained one):

```bash
python -m table_retrieval.experiments.train_reranker --output <new folder>
```

## Stage 2: cells

Cell training and scoring read a saved Stage 1 run, `results/stage1/val/fusion.run` by default.
The released cell model was trained and scored on the reranked run, so pass that to reproduce it:

```bash
python -m table_retrieval.experiments.train_cells \
  --val-stage1-run results/stage1/val_reranked/reranked.run       # -> results/stage2_bge/train
python -m table_retrieval.experiments.evaluate_cells --checkpoint results/stage2_bge/train \
  --stage1-run results/stage1/val_reranked/reranked.run           # -> results/stage2_bge/val_trained
```

Without `--checkpoint`, `evaluate_cells` scores the pretrained BGE-M3. Add `--split test` for Test.
Each positive cell is trained against four negatives from that question's tables judged irrelevant;
the epoch with the best Val nDCG@5 is kept. `--check-data` checks the inputs without loading a model.

## Run everything

```bash
bash table_retrieval/experiments/setup.sh     # makes table_retrieval/experiments/.venv
bash table_retrieval/experiments/run_all.sh   # run_tables.sh, then run_cells.sh
```

The scripts do not rerank. `EXPERIMENT_RESULTS_DIR`, `EXPERIMENT_DATA_DIR` and
`EXPERIMENT_DEVICE` change the output folder, dataset and device.
