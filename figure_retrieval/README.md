# Figure retrieval

Given a question, this finds the figures in our papers that help answer it. It looks at the
figure images themselves, not just their captions. The router calls it whenever a question
needs figures.

(Searching figures by their caption text instead is done in [text_retrieval/](../text_retrieval/README.md).)

## Try it

From the repository folder, on a GPU with about 30 GB free:

```python
from figure_retrieval.search import FigureSearcher

searcher = FigureSearcher("/mnt/netstore1_home/aubin.mugisha/figure_retrieval/colqwen_revised_v1_index_int8",
                          device="cuda:0")
searcher.search("How does accuracy change with model size?", top_k=5)
```

## How it works

1. We use ColQwen2.5, a model that can read both text and images.
2. We fine-tuned it on our training questions so it learns which figures answer which questions.
3. We ran the model once over all 341,070 figure images and saved the result as an index.
   A new question is then compared with the index, without opening any image.

A figure can be split into panels (a), (b), ... on disk. The labels always name the whole
figure, so a panel counts as its whole figure everywhere.

## What's in the folder

| | |
|---|---|
| `search.py` | the live search the router uses, and building the index |
| `model.py`, `data.py`, `metrics.py` | the model, the data files, the scores |
| `train/` | fine-tuning the model |
| `evaluate/` | scoring a model on Val or Test, and comparing models |
| `prepare_labels.py` | run once: labels for the revised questions |
| `paths.sh` | where the shell scripts read data and write results |
| `assets.py`, `release.json` | download the fine-tuned model |
| `tests/` | `python -m pytest figure_retrieval/tests` (CPU, a few seconds) |

## Common tasks

**Get the fine-tuned model** on a new machine. It goes to `figure_retrieval/model/colqwen_revised_v1`;
the base ColQwen2.5 model downloads from Hugging Face the first time it loads:

```bash
python -m figure_retrieval.assets download
```

The index (25 GB) is too big for GitHub. Use the lab server copy in the Try it example above,
or build your own (below).

**Train a new model.** This uses all visible GPUs and saves the best version as `best_adapter`:

```bash
RUN_NAME=my_run figure_retrieval/train/train.sh
```

**Score it on Val**, and compare it with the base model:

```bash
ADAPTER=/mnt/netstore1_home/aubin.mugisha/figure_retrieval/my_run/best_adapter figure_retrieval/evaluate/run_2x2.sh
python -m figure_retrieval.evaluate.compare --split Val
```

**Use it in the live system.** Scan the corpus with `--save_embeddings` to save every image's
vectors (see `python -m figure_retrieval.evaluate.scan --help`), build the index from them,
then point `figure.index` in `router/settings.json` at the new folder:

```bash
python -m figure_retrieval.search build --vectors <saved vectors folder> --output <new index folder>
```

## Data and outputs

| | Where |
|---|---|
| Questions | `/mnt/netstore1_home/behrooz.mansouri/SciDis/SciDis_Queries_Revised/` |
| Labels | `/mnt/netstore1_home/aubin.mugisha/scidis_revised/figure/` |
| Images | `/mnt/netstore1_home/behrooz.mansouri/SciDis/25_0X/figures/images/` |
| Models, runs, indexes | `/mnt/netstore1_home/aubin.mugisha/figure_retrieval/` |

All paths are set in `paths.sh` and can be changed there.

## Current status

- Live model: `colqwen_revised_v1`, Val nDCG@10 = 0.579.
- About 168,000 figures that exist only as SVG are not in the live index yet.
- About 90 images can't be opened (file permissions). None of them is a correct answer.
