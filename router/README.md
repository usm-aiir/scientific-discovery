# Router

The router reads a question and decides where to look: **tables**, **figures**, **text**, or a mix.
Then it searches those places and returns all results in one package.

```
question ──► router (ModernBERT) ──► table search  ─┐
                                 ├─► figure search ─┼──► one package of ranked results
                                 └─► text search   ─┘
```

## What is in this folder

| Folder | What it does |
|---|---|
| `router_src/` | The router model: train it, test it, use it ([details](router_src/README.md)) |
| `pipeline/` | Runs the whole search. `search.py` is the main code, `contract.py` is the result format, `labels.py` scores results, `check_integration.py` tests everything end to end |
| `rewrite_src/` | An experiment: rewriting and splitting questions with Gemma ([details](rewrite_src/README.md)) |
| `tests/` | Quick tests. No GPU or model needed |

## Set up (once)

```bash
# from the repository root
pip install -r requirements.txt
pip install -e .

# from router/
cd router
python -m pipeline.assets download     # router model and routing data
```

Each search source needs its own files. All paths are in `pipeline/settings.json`.

| Source | Files it needs | Where to get them |
|---|---|---|
| table | table index, reranker | `python -m table_retrieval.assets download` (from the repository root) |
| text | text model, paragraph vectors (~5 GB) | lab server, paths in `settings.json` |
| figure | figure index | lab server, paths in `settings.json` |

If a source's files are missing, that source is skipped and the output says which files are missing. The other sources still work.

## Try it

```bash
# Ask one question; the result is saved as JSON
python -m pipeline.search --query "How does REGEN compare with MAGVIT-v2 on DAVIS 2019?" \
    --output results/example.json

# Run 3 Val questions of each type (Table, Figure, Paragraph, Mixed) through everything
python -m pipeline.check_integration
python -m pipeline.check_integration --count 25      # more questions

# Run the tests
python -m pytest tests -q
```

From Python:

```python
from pipeline.search import RoutedSearch, load_config

engine = RoutedSearch.from_config(load_config())        # loads everything once (~4 min)
result = engine.search("How does REGEN compare with MAGVIT-v2 on DAVIS 2019?")

result["routing"]["route"]                   # ['table', 'figure']
result["modalities"]["table"]["items"][0]    # best table: item_id, rank, score, content, source
```

`check_integration` saves every result and a `summary.json` in `results/integration_check_<time>/`.
The summary shows which sources the router picked, whether they were the right ones, and how
many correct items each source found.

## Current results

**Router** (revised Test, 1,000 questions). *Coverage* = the router searched every source the question needs.

| Setting | Coverage | Sources searched per question |
|---|---:|---:|
| Search all three always | 100% | 3.00 |
| **Router v2, cutoff 0.07 (used)** | **95.9%** | **2.09** |
| Router v2, best route only | 79.1% | 1.45 |

**Search sources** (Val, 250 questions each, fine-tuned models):

| Source | nDCG | Recall |
|---|---:|---:|
| Table | 0.897 (nDCG@5) | 0.891 (R@5) |
| Text | 0.597 (nDCG@10) | 0.551 (R@10) |
| Figure | coming soon | |

## Rules we follow

- Train on Train, choose settings on Val, use Test **once** at the end.
- The router only sees the question text.
- Every run writes to a new folder in `results/`; nothing is overwritten.
