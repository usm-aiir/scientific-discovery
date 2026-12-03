# Text retrieval

Find the paragraphs (or figures, through their text) that answer a question, using Sentence-BERT.

- **Stage 1, bi-encoder:** `all-mpnet-base-v2` turns every question and every document into one vector and ranks documents by cosine similarity. It searches the **whole** collection (about 3.4M paragraphs), not just the judged ones.
- **Fine-tuning:** the same model trained on our training questions, so relevant documents score higher.
- **Stage 2, cross-encoder (optional):** re-reads the question together with each of the top 100 results and re-sorts them.

All scripts write TREC run files (`query_id Q0 doc_id rank score tag`) that can be scored against the qrels.

## Set up the environment

Use the shared repository environment (`bash setup.sh` at the repository root, then
`conda activate table-retrieval`); every version is pinned in the root `requirements.txt`.
Check that it worked (should print `True`):

```
python -c "import torch, sentence_transformers; print(torch.cuda.is_available())"
```

Needs Linux with an NVIDIA GPU.

## Data

Questions and labels are the revised set in `SciDis_Queries_Revised`; the corpus is in
Behrooz's directory (`SciDis` = `/mnt/netstore1_home/behrooz.mansouri/SciDis`):

| What | Where |
|---|---|
| Questions | `SciDis/SciDis_Queries_Revised/{Train,Val,Test}_Paragraph.json` (`query_id` like `P_2001`, `query`) |
| Relevance labels | `SciDis/SciDis_Queries_Revised/{Train,Val,Test}_Paragraph_qrels.tsv` (grades 2 / 1 / 0) |
| Paragraphs | `SciDis/25_0X/paragraphs/<paper_id>.json`, one document per paragraph (id like `2504.00001_12`) |
| Figure questions | `SciDis/SciDis_Queries_Revised/{Train,Val,Test}_Figure.json` |
| Figure labels | `<netstore>/scidis_revised/figure/{Split}_Figure_qrels.tsv`, written by `figure_retrieval/prepare_revised_qrels.py` |
| Figure text | `SciDis/25_0X/figures/<paper_id>.json`: caption + `figure_references` |

The revised questions are the original `textGen` / `figureGen` questions and splits with
human-revised wording; the paragraph labels were judged again. `<netstore>` is `~/netstore1`
where it exists, otherwise `/mnt/netstore1_home/<user>`; outputs default to
`<netstore>/text_retrieval` and model downloads to `<netstore>/HF`.

### Using your own data or output folders

The defaults above work as they are. To use other folders, either set the two main folders for every script at once:

```
export SCIDIS_ROOT=/path/to/SciDis          # corpus
export SCIDIS_QUERIES=/path/to/questions    # questions and paragraph labels (default: the revised set)
export FIGURE_QRELS_DIR=/path/to/labels     # figure labels with F_ ids (--task figure)
export TEXT_OUT_ROOT=/path/to/my_outputs    # runs, models and caches (default <netstore>/text_retrieval)
```

or point to individual files with flags:

| Script | Path flags |
|---|---|
| `text_retrieval.py` | `--corpus`, `--query_json`, `--qrels`, `--output`, `--cache_dir` |
| `train_text_retriever.py` | `--corpus`, `--train_json`, `--train_qrels`, `--val_json`, `--val_qrels`, `--output_dir` |
| `rerank_crossencoder.py` | `--run`, `--corpus`, `--query_json`, `--qrels`, `--output` |
| `sbert_full_ranking.py` | `--data_dir`, `--train_json`, `--val_json`, `--test_json`, `--train_qrels`, `--val_qrels`, `--test_qrels`, `--corpus`, `--out_dir` |

`sbert_full_ranking.py` prints the data files it will use before it starts, so you can check them.

## Option A: everything in one script (recommended)

`sbert_full_ranking.py` does the pretrained run, the fine-tuning and the fine-tuned run, all with full ranking on Test:

```
python sbert_full_ranking.py --task paragraph
python sbert_full_ranking.py --task figure
```

- **Training:** (question, more relevant, less relevant) triplets from the graded qrels (2 > 1, 2 > 0, 1 > 0), MultipleNegativesRankingLoss, 5 epochs; the best epoch on Val is kept.
- **Output** (in `<netstore>/text_retrieval/full_ranking/<task>/`): `run_test_pretrained.trec`, `run_test_finetuned.trec`, `best_sbert_model/`, `loss_curve.png`, `results.json` (nDCG@10, MRR, Recall@10/100, P@5).
- `--skip_pretrained` skips the pretrained run; `--test_qrels` points to a different Test qrels file; `--top_k` sets how many results are kept per question (default 100).
- Corpus vectors are cached in chunks, so an interrupted run resumes where it stopped.

## Option B: step by step (paragraphs)

**1. Pretrained retrieval** over all paragraphs:

```
python text_retrieval.py --output ~/netstore1/text_retrieval/runs/pretrained_test.trec
```

**2. Fine-tune** on Train, validating on Val (`--hard_negatives` adds a same-paper negative to each example):

```
python train_text_retriever.py --output_dir ~/netstore1/text_retrieval/models/mpnet_ft
```

Checkpoints are saved during training as `checkpoint-<step>/`; the checkpoint that scores best on Val is saved as `final/`. Use `final/` for retrieval.

**3. Fine-tuned retrieval:**

```
python text_retrieval.py --model ~/netstore1/text_retrieval/models/mpnet_ft/final \
                         --output ~/netstore1/text_retrieval/runs/mpnet_ft_test.trec
```

**4. (Optional) re-rank** the top 100 with a cross-encoder:

```
python rerank_crossencoder.py --run ~/netstore1/text_retrieval/runs/mpnet_ft_test.trec \
                              --output ~/netstore1/text_retrieval/runs/mpnet_ft_ce_test.trec
```

`train_text_retriever.py` and `rerank_crossencoder.py` import from `text_retrieval.py`, so keep the three files in the same folder.

## Earlier results (original questions and labels; paragraphs, Test set, full ranking)

| Model | MRR | nDCG@5 | P@5 |
|---|---|---|---|
| Pretrained `all-mpnet-base-v2` | 0.753 | 0.504 | 0.373 |
| Fine-tuned | **0.836** | **0.606** | **0.445** |

All improvements are significant (paired t-test, p < 0.05). The fine-tuned model is `models/mpnet_ft/final`, the best checkpoint on Val (step 100 of 1,074).