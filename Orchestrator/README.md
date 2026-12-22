# Orchestrator

The Orchestrator sits between retrieval and the answer generator. It takes what
the router found for a question, keeps the tables, figures and paragraphs that
help answer it, and numbers the kept items E1, E2, ... so the answer can cite them.
The answer itself is written by [`generation/`](../generation/README.md).

## How it works

`select_evidence.py` reads one retrieval package (the format in
`router/contract.py`). For each item, `relevance.py` shows
Gemma-4-12B the question and the item and asks whether the item is relevant,
yes or no. Instead of generating an answer, we read the probability of "yes" for
the model's next word. The item is kept if that probability is at least
`keep_threshold`.

Kept items are sorted from most to least likely relevant and numbered in that
order. If nothing is kept, the status is `no_relevant_evidence`. If the model
fails on an item, for example an image that does not open, the item goes under
`judge_errors` and is not kept.

What the model sees for each item:

- table: paper title, caption and rows
- figure: the image (longest side 1,024 px), caption, panel captions and the
  sentences in the paper that mention the figure
- paragraph: paper title and text

Text longer than 8,000 characters is cut, which happens for about 1% of tables.

## Run it

```bash
# search with the router, then judge
python -m Orchestrator.select_evidence --query "..." --output selected.json

# judge saved packages, one per line
python -m Orchestrator.select_evidence --input packages.jsonl --output selected.jsonl
```

`settings.json` sets the model, the GPU and the cutoff. The 12B fits on
one 48 GB GPU, loads in about a minute and takes about 0.35 s per item. With
`--query`, most of the time goes to loading the router and the three search
indexes.

## How the model and cutoff were chosen

We compared Gemma-4-E4B, Gemma-4-12B and Qwen3-VL-8B on 1,000 Val questions
(router cutoff 0.02). An item counts as relevant if its label grade is 1 or 2.

The cutoff, 2.78e-06, is the highest one that keeps 95% of the relevant items on
Val. It is this low because the 12B gives most items a probability very close
to 0 or 1, so keep the scores as they are and do not round them. A cutoff picked
on half of the Val questions still kept 95% on the other half.

Many retrieved items have no label. Each question was written from a few
papers, so we also report a second view where unlabeled items from other papers
count as not relevant. A hand check of 60 such items found 4 that were
relevant, so this view is a little harsh.

On labeled items E4B and the 12B do equally well. In the second view the 12B
keeps fewer wrong items: its precision is 0.064 higher than E4B's (95% bootstrap
interval 0.035 to 0.091). Qwen was never the best of the three.

### Test check

We ran the final setup once on 750 Test questions (table, figure and paragraph;
the Mixed Test labels are not ours to use). The pass rules were written down
before the run, and nothing was tuned on Test.

| | 12B at the cutoff | keep everything | retriever order |
| --- | --- | --- | --- |
| relevant items kept | 0.962 | 1.000 | 0.950 |
| precision, labeled items | 0.868 | 0.758 | 0.763 |
| precision, other-paper items counted | 0.643 | 0.375 | 0.397 |

99.5% of the questions that had a relevant item kept at least one. The rules,
results and run script are in `/mnt/netstore1_home/aubin.mugisha/orchestrator/`
(`test_check_c002_*`, `run_test_check_c002.sh`).

Weak spots:

- Tables lose the most: 93.6% of relevant tables are kept, against 96% for
  figures and 98.5% for paragraphs.
- Figures from other papers often get through: in the second view only 48%
  of the kept figures are relevant.
- It rarely returns `no_relevant_evidence` when nothing relevant was retrieved,
  so the generator still has to deal with weak evidence.

## Testing a change

Change the model, prompt or cutoff on Val only.

```bash
# 1. search every Val question with the router and attach its labels
python -m Orchestrator.evaluation.build_judge_set --output <new folder>
# 2. score every retrieved item with a model
python -m Orchestrator.evaluation.run_judge --judge-set <folder> --model <model folder> --output <run folder>
# 3. compare runs
python -m Orchestrator.evaluation.score_judge --judge-set <folder> --runs <run folder> [...]
```

`score_judge` also reads the output of `select_evidence --input`, and
`--keep-threshold` adds the cutoff in use to the report. `sample_ungraded` picks
unlabeled items for a hand check.

## Files

| File | What it does |
| --- | --- |
| `select_evidence.py` | Judge a package and number the kept items |
| `settings.json` | Model, GPU and cutoff for the judge |
| `relevance.py` | Build the model input for one item and score it (the generator reuses its item text) |
| `evaluation/build_judge_set.py` | Search Val (or Test) questions and attach labels |
| `evaluation/run_judge.py` | Score every item of a judge set with one model |
| `evaluation/score_judge.py` | Precision, recall and items kept for each run |
| `evaluation/sample_ungraded.py` | Sample unlabeled items for a hand check |

## Old files

| Before | Now |
| --- | --- |
| `judging/relevance.py` | `relevance.py` |
| `judge_settings.json` | `settings.json` |
| `generate_answer.py` | `generation/generate_answer.py` (`python -m generation.generate_answer`) |
| `prepare.py`, `workflow.py`, `evaluate.py`, `evaluation/compare_outputs.py`, `judging/{assess_evidence,check_coverage,grounding,propose_answer,run_gemma}.py`, `evidence/`, the old `settings.json` | removed: the old audit path (Gemma-E4B coverage audit and answer drafts), replaced by the relevance judge. It is in git history. |
