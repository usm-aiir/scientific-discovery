# Text retrieval

Finds the paragraphs that answer a question, using Sentence-BERT (`all-mpnet-base-v2`). The model turns a question and a paragraph into one vector each, and the score is their cosine similarity. Every question is searched against the **whole** corpus of about 3.4M paragraphs. We fine-tune the model on our training questions.

The same code can also find figures through their text (`--task figure`): each figure becomes its caption plus up to 5 paragraphs that cite it.

## How it fits together

```
full_ranking.py   pretrained model -> full ranking on Test
                  fine-tune on Train (best checkpoint on Val) -> best_sbert_model/
                  fine-tuned model -> full ranking on Test, and the comparison
                  (the corpus vectors of each model are cached on disk)
        |
search.py         live search for one question over the cached vectors (the router calls TextSearcher)
```

## Files

| File | What it does |
|---|---|
| `search.py` | Live paragraph search used by the router (`TextSearcher`) |
| `full_ranking.py` | The whole experiment in one command (below) |
| `data.py` | Data locations, reading the corpus, questions, labels, run files |
| `rank.py` | Encoding the corpus into the vector cache, exact full ranking, and the scores (nDCG, MRR, Recall, P@5) |
| `train.py` | Training triplets, the validation pool, fine-tuning, the loss plot |
| `tests/` | `python -m pytest text_retrieval/tests` (CPU only) |

Run them as modules from the repository folder, e.g. `python -m text_retrieval.full_ranking --help`.

## Setup

Use the shared environment (`bash setup.sh` at the repository root). All versions are in the root `requirements.txt`. An NVIDIA GPU is needed. Models download to `<netstore>/HF`.

## Data

| What | Where |
|---|---|
| Questions | `SciDis/SciDis_Queries_Revised/{Train,Val,Test}_Paragraph.json` (`query_id` like `P_2001`, `query`) |
| Labels | `SciDis/SciDis_Queries_Revised/{Train,Val,Test}_Paragraph_qrels.tsv` (grades 2 / 1 / 0), see Known issues |
| Paragraphs | `SciDis/25_0X/paragraphs/<paper_id>.json`, one document per paragraph (id like `2504.00001_12`) |
| Figure questions and labels | `SciDis_Queries_Revised/{Split}_Figure.json`, `<netstore>/scidis_revised/figure/{Split}_Figure_qrels.tsv` (from `figure_retrieval/prepare_labels.py`) |
| Figure text | `SciDis/25_0X/figures/<paper_id>.json`: caption and `figure_references` |

`SciDis` is `/mnt/netstore1_home/behrooz.mansouri/SciDis`; `<netstore>` is `~/netstore1` where it exists, otherwise `/mnt/netstore1_home/<user>`. To use other folders, set `SCIDIS_ROOT`, `SCIDIS_QUERIES`, `FIGURE_QRELS_DIR` or `TEXT_OUT_ROOT` (outputs, default `<netstore>/text_retrieval`), or pass `--corpus`, `--data_dir`, `--{train,val,test}_json`, `--{train,val,test}_qrels`, `--out_dir`. The script prints the files it will use before it starts.

## Run the experiment

```
CUDA_VISIBLE_DEVICES=0 python -m text_retrieval.full_ranking --task paragraph
CUDA_VISIBLE_DEVICES=0 python -m text_retrieval.full_ranking --task figure
```

- **Training:** (question, better, worse) triplets from the graded labels (2 > 1, 2 > 0, 1 > 0), MultipleNegativesRankingLoss, 5 epochs. The epoch with the best Val nDCG@10 (each Val question against its labeled paragraphs plus 20,000 random ones) is kept.
- **Output** in `<netstore>/text_retrieval/full_ranking/<task>/`: `run_test_pretrained.trec`, `run_test_finetuned.trec`, `best_sbert_model/`, `loss_curve.png`, `results.json`.
- `--skip_pretrained` skips the pretrained run; `--top_k` sets how many results are kept per question (default 100).
- The corpus vectors go to `<netstore>/text_retrieval/embedding_cache/emb_<model>__<task>_len384__fp16/`. Encoding 3.4M paragraphs takes about an hour once per model; a stopped run continues where it was.

## Live search

The router reads `text.model` and `text.vectors` from `router/pipeline/settings.json`: the fine-tuned model `full_ranking/paragraph_revised_v1/best_sbert_model` and its cached vectors (about 5 GB, all on one GPU). Live search gives the same Val nDCG@10 as the full ranking (0.597).

## Results (revised questions, paragraphs, full ranking)

| Model | Val nDCG@10 | Val MRR | Val Recall@100 |
|---|---|---|---|
| Pretrained `all-mpnet-base-v2` | 0.513 | 0.721 | 0.719 |
| Fine-tuned (`paragraph_revised_v1`) | **0.597** | **0.823** | **0.725** |

From `<netstore>/text_retrieval/full_ranking/paragraph_revised_v1_val/results.json`.

## Known issues

- **The paragraph labels can't be read right now.** Since 2026-12-16 they are in `SciDis_Queries_Revised/qrel/`, a folder only Behrooz can open, so paragraph scoring and training stop with "file not found". Figure labels still work.

## Old commands

| Before | Now |
|---|---|
| `python sbert_full_ranking.py --task paragraph` | `python -m text_retrieval.full_ranking --task paragraph` |
| `from text_retrieval.live import TextSearcher` | `from text_retrieval.search import TextSearcher` |
| `text_retrieval.py`, `train_text_retriever.py`, `rerank_crossencoder.py` | removed (an older step-by-step version of the same experiment, never used on the revised data; in the git history) |
