# Table retrieval

Find relevant tables with BGE + BM25 fusion, then select evidence cells with
the saved cell model. The downloaded setup uses the selected checkpoint and
reranks the table candidates before selecting five tables and five cells.

## Get the saved models

Run from the repository root. Create the environment once, then download:

```bash
bash setup.sh
conda activate table-retrieval
python -m table_retrieval.assets download
```

This downloads release `table-retrieval-v1` and checks the files. The standard
BGE search model downloads automatically on first use. The reranker is the
fine-tuned one in `model/reranker` (not yet in a release; copy it from
`reranker_revised_v1/epoch_1` until it is).
The table corpus stays in Behrooz's directory and must match the saved index.

## Run a batch

The question file is a JSON list with `query_id` and `query` for each question.
Run the test questions from Behrooz's directory:

```bash
python -m table_retrieval.run_batch --input /mnt/netstore1_home/behrooz.mansouri/SciDis/tableGen/table_query_output_v2/Test.json
```

Each run saves a new folder under `results/`. `predictions.jsonl` contains the
retrieved tables and cells with their source IDs. `summary.json` records errors
and timings. This command only retrieves evidence; it does not read answer labels.

`table_retrieval/settings.json` contains the saved model paths and search options.
Add `--device cuda:0` or `--device cpu` to choose a device.

## Evaluate a batch

After a run on `Val.json` or `Test.json`, score it against the labels:

```bash
python -m table_retrieval.evaluate
```

This scores the newest run folder; add a folder path to score another one.
It saves `metrics.json` in that folder: precision, recall and nDCG at 5 for
tables, and precision, recall, F1, nDCG and MRR at 5 for cells.

See [experiments/](experiments/README.md) for training and the full experiment evaluation.

## Cell structure and source context

Cell ranking and returned evidence use the same recovered column headings and
row context. The shared formatter is also used by Stage 2 training and evaluation.
Raw corpus values, table IDs, cell IDs and row/column coordinates are preserved.
For compressed rows, these coordinates still address the stored corpus, not an
expanded visual grid in the source paper.

Exact, unique source-HTML or embedded-span alignment takes priority when available.
Optional HTML lookup accepts both `paper_1` and `paper::T1` table IDs. Without
source spans, an omitted leading group cell is inferred only for repeated named
groups with identical numeric condition sequences and numeric/missing results.
Other shortened body rows carry unknown headings instead of shifted labels.

Evidence includes `row_context`, `header_recovery`, `header_known` and `cell_kind`.
`inferred_leading_rowspan` identifies corpus inference; `aligned_html_spans`
identifies exact source alignment; `ambiguous_ragged_row` means the heading is
unknown. These are structural provenance, not answer-confidence scores.

The representation is now `structural_v2`. Existing model weights and historical
results are unchanged; old retrieval-quality scores do not establish quality for
the new formatting. Restart a running interface to load the updated code and
submit a new question; reopening a saved run preserves its original result.
