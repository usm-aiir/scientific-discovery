# Figure retrieval

Find the scientific figures that answer a question with **ColQwen2.5**. It embeds each figure image as many small vectors (one per image patch) and scores a question against them with late interaction (MaxSim). The base model is fine-tuned with QLoRA on our training questions. Retrieval ranks the full figure corpus and writes a TREC run file that can be scored against the qrels.

Text-based figure retrieval (caption + referencing paragraphs, with Sentence-BERT) is in `text_search/` on the `dev-text` branch.

## Set up the environment

Run from this folder. Create the environment once:

```
bash setup.sh
conda activate colqwen
```

This creates the `colqwen` environment from `environment.yml`, including the CUDA 12.1 build of PyTorch. Run it again to update an existing environment; use `ENV_NAME=other bash setup.sh` for a different name.

Without the script, the same thing with conda directly:

```
conda env create -f environment.yml          # create
conda env update -f environment.yml --prune  # or update an existing one
conda activate colqwen
```

Needs Linux with an NVIDIA GPU.

## Data

Everything is in this directory (`/mnt/netstore1_home/behrooz.mansouri/SciDis`):

| What | Where |
|---|---|
| Questions | `figureGen/figure_query_output/{Train,Val,Test}.json` (`query_id`, `query`) |
| Relevance labels | `figureGen/figure_query_output/{Train,Val,Test}_figure_qrels.tsv` (grades 2 / 1 / 0) |
| Figure metadata | `25_0X/figures/<paper_id>.json` (caption, source URL, `figure_references`) |
| Figure images | `25_0X/figures/images/<image_id>.png` |

An `image_id` is `<paper_id>_<figure>` (e.g. `2504.02634_2`), or `<paper_id>_<figure>_<panel>` for sub-figures (e.g. `2505.02816_10_a`).

## Files

| File | What it does |
|---|---|
| `train_colqwen_qlora.py` | Fine-tunes ColQwen2.5 with QLoRA (GradCache, hard negatives from the same paper) |
| `colqwen_retrieval_finetuned.py` | Retrieves figures for a question set with the base model or a fine-tuned adapter |
| `colqwen_utils.py` | Shared model loading and helper functions |
| `eval_utils.py` | Image indexing, query/qrels loading, image opening and metrics (nDCG, MRR, Recall) |
| `evaluate_colqwen.py` | Compares runs: overall metrics, paired t-test, per-query CSV |
| `run_2_2.sh`, `train_hardneg.sh` | Shell scripts for the 2x2 comparison and hard-negative training runs |
| `*colpali*.py` | Earlier ColPali experiments |

## Fine-tune

GPU required. See the options with:

```
python train_colqwen_qlora.py --help
```

## Retrieve

With the base model, or with a fine-tuned adapter via `--lora_adapter`:

```
python colqwen_retrieval_finetuned.py --lora_adapter <adapter_dir> --output run_test_finetuned.trec
```

Use `--num_workers` to decode images in parallel (much faster). Runs save checkpoints and resume if restarted. By default a failed batch stops the run; `--skip_failed_batches` skips it instead.

## Evaluate

```
python evaluate_colqwen.py \
  --data_dir /mnt/netstore1_home/behrooz.mansouri/SciDis/figureGen/figure_query_output \
  --qrels Test_figure_qrels.tsv --queries Test.json \
  --run pretrained=<path>.trec --run finetuned=<path>.trec \
  --baseline pretrained --challenger finetuned --out per_query.csv
```

Metrics: nDCG@10, MRR, Recall@10, Recall@100 and P@5.

## Known issues

- **Sub-figure mismatch:** the qrels use whole-figure IDs, but some figures exist only as panels (`_a`, `_b`, ...), so those figures can never be retrieved (90 of 702 relevant Test figures).
- **SVGs are skipped:** about 168K figures are SVG files, which the image pipeline doesn't read.
- **Pillow limits:** very large images, PNGs with huge metadata, and slightly truncated files fail to open unless these are set in `eval_utils.py`:
  ```
  from PIL import Image, ImageFile, PngImagePlugin
  Image.MAX_IMAGE_PIXELS = None
  ImageFile.LOAD_TRUNCATED_IMAGES = True
  PngImagePlugin.MAX_TEXT_CHUNK = 1 << 30
  ```
