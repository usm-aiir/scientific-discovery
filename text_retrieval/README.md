# Text retrieval

Given a question, this finds the paragraphs in our papers that help answer it, searching all
3.4 million paragraphs. The router calls it whenever a question needs text.

The same code can also find figures through their text (a figure's caption plus the
paragraphs that mention it), which we compare with [figure_retrieval/](../figure_retrieval/README.md).

## Try it

From the repository folder, on a GPU with about 8 GB free:

```python
import json
from text_retrieval.search import TextSearcher

live = json.load(open("router/settings.json"))[
    "text"
]  # the live model and its saved vectors
searcher = TextSearcher(
    live["model"], live["vectors"], live["corpus_dirs"], device="cuda:0"
)
searcher.search("How does accuracy change with model size?", top_k=5)
```

## How it works

1. We use Sentence-BERT (`all-mpnet-base-v2`), a model that turns a piece of text into a
   vector, so that texts with similar meaning get similar vectors.
2. We fine-tuned it on our training questions.
3. We turned all paragraphs into vectors once and saved them (about an hour, 5 GB). A new
   question is then compared with all of them at once.

## What's in the folder

| | |
|---|---|
| `search.py` | the live search the router uses |
| `full_ranking.py` | the whole experiment in one command |
| `data.py`, `rank.py`, `train.py` | the data files, ranking and scores, fine-tuning |
| `assets.py`, `release.json` | download the fine-tuned model |
| `tests/` | `python -m pytest text_retrieval/tests` (CPU) |

## Common tasks

**Get the fine-tuned model** on a new machine. It goes to `text_retrieval/model/paragraph_revised_v1`:

```bash
python -m text_retrieval.assets download
```

The saved paragraph vectors (5 GB) are too big for GitHub. On the lab server they are in
`/mnt/netstore1_home/aubin.mugisha/text_retrieval/embedding_cache/`; elsewhere, ranking with
`full_ranking.py` builds them for the model in about an hour.

**Run the experiment**: rank with the pretrained model, fine-tune, rank again, and compare.
The best model is saved in `best_sbert_model/`:

```bash
CUDA_VISIBLE_DEVICES=0 python -m text_retrieval.full_ranking --task paragraph
CUDA_VISIBLE_DEVICES=0 python -m text_retrieval.full_ranking --task figure
```

**Use a new model in the live system.** Point `text.model` and `text.vectors` in
`router/settings.json` at the new model and the vectors the experiment saved for it.

## Data and outputs

| | Where |
|---|---|
| Questions and paragraph labels | `/mnt/netstore1_home/behrooz.mansouri/SciDis/SciDis_Queries_Revised/` |
| Paragraphs | `/mnt/netstore1_home/behrooz.mansouri/SciDis/25_0X/paragraphs/` |
| Figure labels | `/mnt/netstore1_home/aubin.mugisha/scidis_revised/figure/` |
| Models and runs | `/mnt/netstore1_home/aubin.mugisha/text_retrieval/full_ranking/` |
| Saved paragraph vectors | `/mnt/netstore1_home/aubin.mugisha/text_retrieval/embedding_cache/` |

The script prints the files it will use before it starts. Other locations can be given with
the options in `--help` or the variables listed at the top of `data.py`.

## Current status

| Model (Val, paragraphs) | nDCG@10 | MRR | Recall@100 |
|---|---|---|---|
| Pretrained | 0.513 | 0.721 | 0.719 |
| Fine-tuned (`paragraph_revised_v1`, live) | **0.597** | **0.823** | **0.725** |

- The paragraph labels can't be read right now: since 2026-12-16 they are in
  `SciDis_Queries_Revised/qrel/`, which only Behrooz can open. Training and scoring on
  paragraphs stop with "file not found" until this is fixed. Figure labels still work.
