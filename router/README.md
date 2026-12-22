# Router

The router reads a question and decides where to look: **tables**, **figures**, **text**, or a mix.
Then it searches those places and returns all results in one package.

```
question ──► router (ModernBERT) ──► table search  ─┐
                                 ├─► figure search ─┼──► one package of ranked results
                                 └─► text search   ─┘
```

The Orchestrator uses `router.search.RoutedSearch` and reads the package format in `router/contract.py`.

## Layout

```text
router/
  search.py             RoutedSearch: route the question, call each search, build the package (also a CLI)
  contract.py           the package format, and TREC lines from a package
  labels.py             relevance labels of the revised SciDis questions, and the scores used on them
  check_integration.py  run Val questions of every type through everything and score them
  assets.py             download the router model and routing data (release.json)
  settings.json         paths of every model and index, devices, top-k, router cutoff
  routing/              the router model: data, model, train, evaluate (routing/README.md)
  rewrite/              experiment: rewrite or split questions with Gemma (rewrite/README.md)
  data/ model/ results/ (not in git)
  tests/                local tests (not in git)
```

## Set up (once)

From the repository root:

```bash
pip install -r requirements.txt
pip install -e .
python -m router.assets download     # router model and routing data
```

Each search source needs its own files. All paths are in `router/settings.json`.

| Source | Files it needs | Where to get them |
|---|---|---|
| table | table index, reranker, cell model | `python -m table_retrieval.assets download` |
| text | text model, paragraph vectors (~5 GB) | lab server, paths in `settings.json` |
| figure | figure index (~25 GB on the GPU) | lab server, paths in `settings.json` |

If a source's files are missing, that source is skipped and the output says which files are missing. The other sources still work.

## Try it

From the repository root:

```bash
# One question; the result is saved as JSON
python -m router.search --query "How does REGEN compare with MAGVIT-v2 on DAVIS 2019?" \
    --output router/results/example.json

# 3 Val questions of each type (Table, Figure, Paragraph, Mixed) through everything
python -m router.check_integration
python -m router.check_integration --count 25      # more questions
```

## Current results

**Router** (revised Test, 1,000 questions). *Coverage* = the router searched every source the question needs.
*Points lost* = nDCG@10 lost because the router skipped a needed source.

| Cutoff | Coverage | Sources searched per question | Points lost |
|---|---:|---:|---:|
| **0.02 (used)** | **98.9%** | **2.43** | **0.7** |
| 0.07 (old) | 95.9% | 2.09 | 2.0 |

**Search sources** (Val, 250 questions each, fine-tuned models):

| Source | nDCG | Recall |
|---|---:|---:|
| Table | 0.897 (nDCG@5) | 0.891 (R@5) |
| Text | 0.597 (nDCG@10) | 0.551 (R@10) |
| Figure | coming soon | |

## Old commands

Everything now runs from the repository root as part of the `router` package.

| Before (from `router/`) | Now (from the repository root) |
|---|---|
| `python -m pipeline.search` | `python -m router.search` |
| `python -m pipeline.check_integration` | `python -m router.check_integration` |
| `python -m pipeline.assets download` | `python -m router.assets download` |
| `from pipeline.contract import ...` | `from router.contract import ...` |
| `pipeline/settings.json`, `pipeline/release.json` | `router/settings.json`, `router/release.json` |
| `router_src.train`, `router_src.evaluate`, `router_src.data` | `router.routing.train`, `.evaluate`, `.data` |
| `router_src.common`, `router_src.inference` | `router.routing.model` |
| `rewrite_src.*` | `router.rewrite.*` |
