# Router

The router reads a question and decides where the answer could be: in **tables**, **figures**,
**text**, or a mix. It then runs those searches and returns everything they found in one
package. The Orchestrator gets all its search results through the router.

```
question ──► router model ──► table search  ─┐
                         ├──► figure search ─┼──► one package of ranked results
                         └──► text search   ─┘
```

## Try it

From the repository folder:

```bash
python -m router.search --query "How does REGEN compare with MAGVIT-v2 on DAVIS 2019?" --output result.json
```

`result.json` shows which sources were chosen and what each one found.

## How it works

1. A small model (ModernBERT) reads only the question and gives each source a score.
2. Every source that scores above a low cutoff is searched. The cutoff is low on purpose:
   searching a source that wasn't needed costs a little time, but skipping one that was
   needed loses the answer.
3. Each search runs and its results are put in one shared format, described in `contract.py`.
   If a source's files are missing, that source is reported as unavailable and the others still run.

## What's in the folder

| | |
|---|---|
| `search.py` | route a question and run the searches (`RoutedSearch`, used by the Orchestrator) |
| `contract.py` | the format of the package |
| `settings.json` | where every model and index is, which GPU each uses, how many results to return |
| `labels.py` | the relevance labels, and scoring results against them |
| `check_integration.py` | run a few questions of each type through everything, as a check |
| `assets.py`, `release.json` | download the router model and data |
| `routing/` | the router model: training and scoring ([routing/README.md](routing/README.md)) |
| `rewrite/` | experiment: rewriting questions with an LLM ([rewrite/README.md](rewrite/README.md)) |
| `tests/` | `python -m pytest router/tests` (kept locally, not in git yet) |

## Common tasks

**Set up on a new machine.** Download the router model and data:

```bash
python -m router.assets download
```

The searches need their own files: tables from `python -m table_retrieval.assets download`,
text and figures from the lab server (paths in `settings.json`).

**Check that everything works together** after a change. This runs 3 Val questions of each
type and saves the results and a summary in a new folder under `router/results/`:

```bash
python -m router.check_integration
python -m router.check_integration --count 25      # a larger sample
```

## Current status

**Routing** (Test, 1,000 questions): the router chose every source a question needs for 98.9%
of the questions, searching 2.4 of the 3 sources on average.

**Searches** (Val, 250 questions each, live models):

| Source | Score |
|---|---|
| Tables | nDCG@5 0.897 |
| Text | nDCG@10 0.597 |
| Figures | nDCG@10 0.579 |

- The figure index needs about 25 GB of GPU memory. If the GPU is shared, put figures on a
  GPU of their own in `settings.json`.
