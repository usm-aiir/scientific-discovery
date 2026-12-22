# Figure retrieval

Finds the scientific figures that answer a question, using **ColQwen2.5**, a model that reads images directly. It turns a question into many small vectors (one per word piece) and an image into many vectors (one per image patch). An image's score is MaxSim: for each question vector take the best-matching image vector, then add these up.

We fine-tune the model with LoRA on our training questions. Searching for figures by their captions and citing paragraphs instead is done in [`text_retrieval/`](../text_retrieval/README.md) (`python -m text_retrieval.full_ranking --task figure`).

## How it fits together

```
prepare_labels.py   labels with the revised question ids (run once)
        |
train/train.sh      fine-tune ColQwen  ->  <run>/best_adapter
        |
evaluate/scan.py    score every image for the Val/Test questions  ->  run file + saved image vectors
        |
search.py build     saved vectors  ->  8-bit index
        |
search.py           live search for one question (the router calls FigureSearcher)
```

## Files

| File | What it does |
|---|---|
| `search.py` | Live search used by the router (`FigureSearcher`), and `build`, which turns saved vectors into the index |
| `data.py` | Image files and ids, questions, labels, run files. A panel always counts as its whole figure |
| `metrics.py` | nDCG, Recall and MRR |
| `model.py` | Loading ColQwen, the question prefix, encoding questions, keeping the top k |
| `prepare_labels.py` | Writes figure (or table) labels with the revised `F_` (or `T_`) question ids |
| `paths.sh` | Data, output and model-cache locations for the shell scripts |
| `train/train.py`, `train/train.sh` | Fine-tuning, and the recipe we use |
| `train/loss.py` | The contrastive loss and GradCache, which lets a big batch fit on one GPU |
| `evaluate/scan.py` | Scores every image for a set of questions; writes a TREC run file and can save the image vectors |
| `evaluate/run_2x2.sh` | Base vs fine-tuned model, each in bf16 and 4-bit |
| `evaluate/compare.py` | Compares run files: mean scores, paired t-test, a CSV with one row per question |
| `tests/` | `python -m pytest figure_retrieval/tests` (CPU only, a few seconds) |

Run Python files as modules from the repository folder, e.g. `python -m figure_retrieval.evaluate.scan --help`. The shell scripts can be run from anywhere.

## Setup

Use the shared environment (`bash setup.sh` at the repository root). All versions are in the root `requirements.txt`. Training and scanning need an NVIDIA GPU. Models download to `HF_HOME` (set in `paths.sh` to the netstore, because the local disk is small).

## Data

| What | Where |
|---|---|
| Questions | `SciDis/SciDis_Queries_Revised/{Train,Val,Test}_Figure.json` (`query_id` like `F_14`, `query`) |
| Labels | `<netstore>/scidis_revised/figure/{Train,Val,Test}_Figure_qrels.tsv` (grades 2 / 1 / 0) |
| Figure captions and citing paragraphs | `SciDis/25_0X/figures/<paper_id>.json` |
| Figure images | `SciDis/25_0X/figures/images/<image_id>.png` |

`SciDis` is `/mnt/netstore1_home/behrooz.mansouri/SciDis`; `<netstore>` is `~/netstore1` where it exists, otherwise `/mnt/netstore1_home/<user>`. Any location in `paths.sh` can be changed with an environment variable (`NETSTORE`, `SCIDIS_ROOT`, `SCIDIS_QUERIES`, `FIGURE_QRELS_DIR`, `IMAGE_DIRS`, `FIGURE_OUT_ROOT`, `HF_HOME`).

An image id is `<paper_id>_<figure>` (`2504.02634_2`), or `<paper_id>_<figure>_<panel>` for a panel (`2505.02816_10_a`). The labels name whole figures, and many figures exist on disk only as panels, so every score counts a panel as its whole figure.

The revised questions have no figure labels of their own. `prepare_labels.py` takes the original labels, adds the `F_` prefix, checks that labels and questions match one to one, and records checksums:

```
python -m figure_retrieval.prepare_labels --output_dir <netstore>/scidis_revised/figure
```

## Train

```
figure_retrieval/train/train.sh                                    # all visible GPUs
RUN_NAME=colqwen_lr1e-4 figure_retrieval/train/train.sh --lr 1e-4  # extra arguments change the recipe
```

It writes to `<netstore>/figure_retrieval/<RUN_NAME>` and keeps the adapter with the best Val nDCG@10 in `best_adapter`. The 32 questions per step are split across the GPUs. Every option: `python -m figure_retrieval.train.train --help`.

## Score a model

Base and fine-tuned, each in bf16 and 4-bit, on Val (`SPLIT=Test` only for the final numbers):

```
ADAPTER=<netstore>/figure_retrieval/<RUN_NAME>/best_adapter figure_retrieval/evaluate/run_2x2.sh
python -m figure_retrieval.evaluate.compare --split Val
```

Or one scan, on two GPUs, saving the image vectors for the live index:

```
torchrun --standalone --nproc_per_node=2 -m figure_retrieval.evaluate.scan \
  --query_json <questions> --qrels <labels> --lora_adapter <adapter> \
  --output val.trec --save_embeddings <vectors folder>
```

A scan saves checkpoints and continues where it stopped if you run the same command again. By default a batch that fails stops the scan; `--skip_failed_batches` skips it instead.

## Live search

Build the index once from a scan's saved vectors, then point `figure.index` in `router/pipeline/settings.json` at it:

```
python -m figure_retrieval.search build --vectors <vectors folder> --output <new index folder>
```

The current index is `<netstore>/figure_retrieval/colqwen_revised_v1_index_int8` (341,070 images, 25 GB). The whole index sits on one GPU, next to the model. On Val its nDCG@10 equals a full bf16 scan (0.579 vs 0.578).

## Known issues

- **SVG figures are not in the live index.** About 168,000 figures exist only as SVG. They have been converted and indexed separately (`<netstore>/figure_retrieval/svg_full`) but are not connected to the live search yet.
- **About 90 images can't be read** because of file permissions in Behrooz's folder. None of them is a correct answer.

## Old commands

| Before | Now |
|---|---|
| `python colqwen_retrieval_finetuned.py ...` | `python -m figure_retrieval.evaluate.scan ...` |
| `python train_colqwen_qlora.py ...` | `python -m figure_retrieval.train.train ...` |
| `./train_colqwen.sh`, `./train_hardneg.sh` | `train/train.sh` (single-GPU example in its header) |
| `./run_2_2.sh` | `evaluate/run_2x2.sh` |
| `python evaluate_colqwen.py ...` | `python -m figure_retrieval.evaluate.compare ...` |
| `python prepare_revised_qrels.py ...` | `python -m figure_retrieval.prepare_labels ...` |
| `python -m figure_retrieval.live build ...`, `from figure_retrieval.live import FigureSearcher` | `python -m figure_retrieval.search build ...`, `from figure_retrieval.search import FigureSearcher` |

The old ColPali scripts were removed; they are in the git history.
