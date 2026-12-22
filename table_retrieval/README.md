# Table retrieval

Finds the tables that answer a question, then picks the evidence cells inside them.

- **Stage 1, tables (`tables/`):** BM25 and BGE-M3 each rank the whole corpus, reciprocal-rank
  fusion merges the two lists, and our fine-tuned BGE reranker reorders the top 10. Five tables are kept.
- **Stage 2, cells (`cells/`):** every cell of those tables gets a short text (row label, column
  headers, value, caption), our fine-tuned BGE-M3 cell model scores it against the question, and
  the five best cells are kept, from any of the tables.

The router calls this through `table_retrieval.search.EvidencePipeline`.

## Layout

```text
table_retrieval/
  search.py         one question in, tables and cells out (EvidencePipeline, settings, CLI)
  run_batch.py      run search on a question file and save predictions.jsonl
  evaluate.py       score a run_batch folder against the Val or Test labels
  metrics.py        all scoring: table run files, saved table lists, cells
  data.py           shared helpers: dataset paths, ids, JSON and TREC files, devices
  assets.py         download and check the released models (release.json)
  settings.json     which saved models search loads, and how many tables and cells to return
  tables/           Stage 1
    index.py        table text, BM25, BGE vectors, loading a saved index
    search.py       fusion and RetrievalPipeline
    reranker.py     the fine-tuned table reranker
  cells/            Stage 2
    cells.py        split a table into cell records (rNcM ids, row label, headers)
    structure.py    recover headers and row context; the text the cell model reads
    html.py         optional: read table structure from the paper's HTML
    model.py        the cell model (BGE-M3) and cell ranking
    search.py       pool the cells of all candidate tables and keep the best
  experiments/      build the index, train and evaluate each stage (see experiments/README.md)
  model/            saved models (not in git): index/, reranker/, cell_model/
  tests/            local tests (not in git)
```

## Get the saved models

From the repository root, create the environment once, then download:

```bash
bash setup.sh
conda activate table-retrieval
python -m table_retrieval.assets download
```

This downloads release `table-retrieval-v1` (index and cell model) into `model/` and checks the files.
The fine-tuned reranker in `model/reranker` is not in a release yet; copy it from
`reranker_revised_v1/epoch_1` until it is. The table corpus stays in Behrooz's folder and must
match the saved index:

```text
/mnt/netstore1_home/behrooz.mansouri/SciDis/tableGen/table_query_output_v2/
```

## Search

One question:

```bash
python -m table_retrieval.search "which model has the best F1 on SQuAD?"
```

A question file (a JSON list with `query_id` and `query`):

```bash
python -m table_retrieval.run_batch --input /mnt/netstore1_home/behrooz.mansouri/SciDis/tableGen/table_query_output_v2/Val.json
```

Each run makes a new folder under `results/`: `predictions.jsonl` holds the tables and cells
with their source ids, `summary.json` the errors and timings. Add `--device cuda:0` or
`--device cpu` to choose a device. This step never reads labels.

Score the newest run (or pass a folder):

```bash
python -m table_retrieval.evaluate
```

It saves `metrics.json` in the run folder: precision, recall and nDCG at 5 for tables, and
precision, recall, F1, nDCG and MRR at 5 for cells. Use Val for any tuning; Test is for final numbers only.

## Cell ids and headers

Cell ids are `r{row}c{column}`, one-based, over the corpus rows including header rows:
`r2c3` is `Corpus.json` `rows[1][2]`. Ids, coordinates and values are never changed.

Headers are recovered in this order: an exact match to the paper HTML or the scraper's cell
spans, then safe guesses from the corpus rows. Each cell says how its header was found:

- `header_recovery`: `aligned_html_spans` (exact match to the source), `inferred_leading_rowspan`
  (guessed from repeated row groups), `ambiguous_ragged_row` (header unknown), or `original`.
- `header_known`: false when the header is only `Column N`.
- `row_context` and `cell_kind` (`header` or `body`).

These describe where a header came from, not how sure the answer is.
The cell text format is `structural_v2`.

## Old commands

| Before | Now |
|---|---|
| `table_retrieval.pipeline.EvidencePipeline` | `table_retrieval.search.EvidencePipeline` |
| `table_retrieval.live.stage1.*` | `table_retrieval.tables.index`, `.search`, `.reranker` |
| `table_retrieval.live.stage2.*` | `table_retrieval.cells.cells`, `.structure`, `.html`, `.model`, `.search` |
| `live.stage1.artifacts.resolve_device` | `table_retrieval.data.resolve_device` |
| `experiments.stage1.build_index` | `experiments.build_index` |
| `experiments.stage1.evaluate` | `experiments.evaluate_tables` |
| `experiments.stage1.rerank` | `experiments.rerank_tables` |
| `experiments.stage1.train_reranker` | `experiments.train_reranker` |
| `experiments.stage2_bge.train` / `.evaluate` | `experiments.train_cells` / `.evaluate_cells` |
| `experiments.stage2_bge.config.json` | `experiments/cell_config.json` |
| `experiments/scripts/run_stage1.sh`, `run_stage2.sh` | `experiments/run_tables.sh`, `run_cells.sh` |
| `live/stage2/cli.py`, `config.example.json` | removed (unused) |
