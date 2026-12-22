# Orchestrator

The router finds many items for a question, and some of them don't help. The Orchestrator
reads each one and keeps only those that help answer the question, numbered E1, E2, ... so the
answer can cite them. The answer itself is written by [generation/](../generation/README.md).

## Try it

From the repository folder:

```bash
python -m Orchestrator.select_evidence --query "How does REGEN compare with MAGVIT-v2 on DAVIS 2019?" \
    --output selected.json
```

This searches with the router, then judges every item. `selected.json` lists the kept items
in order, then the rejected ones.

## How it works

1. For each item, a vision-language model (Gemma-4-12B) is shown the question and the item:
   a table's caption and rows, a figure's image and caption, or a paragraph.
2. It is asked: does this item help answer the question, yes or no? We don't let it write
   an answer; we read how likely it was to say "yes".
3. Items above a cutoff are kept, most likely first. The cutoff is very low on purpose, so
   that 95% of the relevant items are kept. The generator can ignore a weak item, but it
   can't use one we dropped.

The model, GPU and cutoff are in `settings.json`. The model needs one 48 GB GPU and takes
about a third of a second per item. The first run downloads it from Hugging Face (23 GB) into
`HF_HOME` (see the root README's Setup); later runs reuse it.

## What's in the folder

| | |
|---|---|
| `select_evidence.py` | judge the items of a question and number the kept ones |
| `relevance.py` | what the model is shown, and reading its yes/no |
| `settings.json` | model, GPU and cutoff |
| `evaluation/` | testing a new model, prompt or cutoff (below) |
| `tests/` | `python -m pytest Orchestrator/tests` (CPU, a few seconds) |

## Common tasks

**Judge saved search results**, one per line (for example, a whole question set):

```bash
python -m Orchestrator.select_evidence --input packages.jsonl --output selected.jsonl
```

**Test a change** to the model, prompt or cutoff, on Val only:

```bash
# 1. search every Val question and attach its labels (once)
python -m Orchestrator.evaluation.build_judge_set --output <new folder>
# 2. score every item with a model
python -m Orchestrator.evaluation.run_judge --judge-set <folder> --model <model folder> --output <run folder>
# 3. compare runs
python -m Orchestrator.evaluation.score_judge --judge-set <folder> --runs <run folder> [<run folder> ...]
```

All runs so far are in `/mnt/netstore1_home/aubin.mugisha/orchestrator/`.

## Current status

We compared three models on Val and chose Gemma-4-12B: it kept the same relevant items as
the smaller Gemma-4-E4B, but fewer wrong ones. Qwen3-VL-8B was never the best.

Final check, run once on 750 Test questions:

| | Our judge | Keep everything |
|---|---:|---:|
| Relevant items kept | 96% | 100% |
| Kept items that are relevant | 87% | 76% |

Weak spots:

- Tables lose the most: 94% of relevant tables are kept, against 96% of figures and 99% of paragraphs.
- Figures from unrelated papers often get through.
- When the search found nothing relevant, it rarely says so; it still keeps something.

Many items have no label at all, since each question was written from a few papers.
`score_judge` also reports a stricter view where those count as wrong; a hand check found
that view is a little too harsh (4 of 60 such items were in fact relevant).
