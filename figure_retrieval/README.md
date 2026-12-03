# Figure retrieval

Find the scientific figures that answer a question with **ColQwen2.5**. It embeds each figure image as many small vectors (one per image patch) and scores a question against them with late interaction (MaxSim). The base model is fine-tuned with QLoRA on our training questions. Retrieval ranks the full figure corpus and writes a TREC run file that can be scored against the qrels.

Text-based figure retrieval (caption + referencing paragraphs, with Sentence-BERT) is in [`text_retrieval/`](../text_retrieval/README.md) (`sbert_full_ranking.py --task figure`).

## Set up the environment

Use the shared repository environment (`bash setup.sh` at the repository root, then
`conda activate table-retrieval`); every version is pinned in the root `requirements.txt`.
Needs Linux with an NVIDIA GPU.

## Data

| What | Where |
|---|---|
| Questions | `SciDis/SciDis_Queries_Revised/{Train,Val,Test}_Figure.json` (`query_id` like `F_14`, `query`) |
| Relevance labels | `<netstore>/scidis_revised/figure/{Train,Val,Test}_Figure_qrels.tsv` (grades 2 / 1 / 0) |
| Figure metadata | `SciDis/25_0X/figures/<paper_id>.json` (caption, source URL, `figure_references`) |
| Figure images | `SciDis/25_0X/figures/images/<image_id>.png` |

`SciDis` is `/mnt/netstore1_home/behrooz.mansouri/SciDis`. The revised questions are the
original `figureGen/figure_query_output` questions and splits with human-revised wording;
their source figures are unchanged. The revised folder has no figure labels, so
`prepare_revised_qrels.py` writes the original whole-figure labels with the `F_` ids, checks
that labels and questions match one to one, and records checksums in `manifest.json`:

```
python prepare_revised_qrels.py --output_dir <netstore>/scidis_revised/figure
```

`<netstore>` is `~/netstore1` where it exists, otherwise `/mnt/netstore1_home/<user>`.
`paths.sh` holds every default location for the shell scripts; override any of them with an
environment variable (`NETSTORE`, `SCIDIS_ROOT`, `SCIDIS_QUERIES`, `FIGURE_QRELS_DIR`,
`IMAGE_DIRS`, `FIGURE_OUT_ROOT`, `HF_HOME`).

An `image_id` is `<paper_id>_<figure>` (e.g. `2504.02634_2`), or `<paper_id>_<figure>_<panel>` for sub-figures (e.g. `2505.02816_10_a`).

## Files

| File | What it does |
|---|---|
| `train_colqwen_qlora.py` | Fine-tunes ColQwen2.5 with QLoRA (GradCache, hard negatives from the same paper) |
| `colqwen_retrieval_finetuned.py` | Retrieves figures for a question set with the base model or a fine-tuned adapter |
| `colqwen_utils.py` | Shared model loading and helper functions |
| `eval_utils.py` | Image indexing, query/qrels loading, image opening and metrics (nDCG, MRR, Recall) |
| `evaluate_colqwen.py` | Compares runs: overall metrics, paired t-test, per-query CSV |
| `prepare_revised_qrels.py` | Writes the figure labels with the revised `F_` question ids |
| `paths.sh` | Default data, output and model-cache locations for the shell scripts |
| `train_colqwen.sh` | Main training recipe (Behrooz's `run_pipeline.sh`) on all visible GPUs |
| `run_2_2.sh`, `train_hardneg.sh` | 2x2 retrieval comparison (Val by default) and single-GPU hard-negative training |
| `*colpali*.py` | Earlier ColPali experiments |

## Fine-tune

GPU required. `train_colqwen.sh` trains on the revised Train questions, keeps the adapter
with the best Val nDCG@10, and writes to `<netstore>/figure_retrieval/<RUN_NAME>`:

```
./train_colqwen.sh
RUN_NAME=colqwen_lr1e-4 ./train_colqwen.sh --lr 1e-4   # extra arguments override the recipe
```

The batch of 32 is global and split across GPUs; GradCache keeps memory per GPU bounded.
See every option with `python train_colqwen_qlora.py --help`.

## Retrieve

Base and fine-tuned models, in bf16 and 4-bit, on Val (use `SPLIT=Test` only for the final comparison):

```
ADAPTER=<netstore>/figure_retrieval/<RUN_NAME>/best_adapter ./run_2_2.sh
```

Or one run directly, with the base model or a fine-tuned adapter via `--lora_adapter`:

```
python colqwen_retrieval_finetuned.py --query_json <questions> --qrels <labels> \
  --lora_adapter <adapter_dir> --output run_val_finetuned.trec
```

Use `--num_workers` to decode images in parallel (much faster). Runs save checkpoints and resume if restarted. By default a failed batch stops the run; `--skip_failed_batches` skips it instead.

## Evaluate

```
python evaluate_colqwen.py --split Val \
  --run pretrained=<path>.trec --run finetuned=<path>.trec \
  --baseline pretrained --challenger finetuned --out per_query.csv
```

With no `--run`, it compares the four `run_2_2.sh` runs for `--split`.

Metrics: nDCG@10, MRR, Recall@10, Recall@100 and P@5.

## Known issues

- **Sub-figure mismatch:** the qrels use whole-figure IDs, but some figures exist only as panels (`_a`, `_b`, ...), so those figures can never be retrieved. With the revised labels: 953 of 5,532 relevant Train pairs, 120 of 709 Val and 91 of 711 Test.
- **SVGs are skipped:** about 168K figures are SVG files, which the image pipeline doesn't read.
- **Pillow limits:** very large images, PNGs with huge metadata, and slightly truncated files fail to open unless these are set in `eval_utils.py`:
  ```
  from PIL import Image, ImageFile, PngImagePlugin
  Image.MAX_IMAGE_PIXELS = None
  ImageFile.LOAD_TRUNCATED_IMAGES = True
  PngImagePlugin.MAX_TEXT_CHUNK = 1 << 30
  ```
