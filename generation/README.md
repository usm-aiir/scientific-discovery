# Answer generation

Writes the answer to a question from the evidence the Orchestrator kept, citing each item as [E1], [E2], ...

```
question ──► router ──► Orchestrator (keeps relevant items, numbers them E1, E2, ...) ──► generation ──► answer
```

This is a baseline: one model call per question, no planning or follow-up searches yet.

## Run it

```bash
# 1. retrieve and keep the relevant items (see Orchestrator/README.md)
python -m Orchestrator.select_evidence --input packages.jsonl --output selected.jsonl
# 2. answer from the kept items
python -m generation.generate_answer --input selected.jsonl --model <model folder> --output answers.jsonl
```

`--device cuda:N` puts the model on one GPU (default `cuda:0`); `--device auto` spreads a large
model over all GPUs.

The model sees the question and every kept item: tables and paragraphs as text (the same text the
relevance judge reads, with the full header of each table column), figures as images with their
caption and the sentences that mention them. It is told to answer only from those items, to cite
the item after each statement, and to say which part of the question the evidence does not cover.

Each output line has the answer, the ids it cites, `bad_citations` (ids that match no kept item),
token counts, `hit_token_limit` (the answer was cut at 800 new tokens) and the time taken.

## Results so far (Val, small samples)

Answers were scored by Gemma-4-12B as an answer judge. On 234 answer items labeled by Claude
(not yet checked by a person) it agreed with those labels with kappa 0.92. All runs and scripts are in `/mnt/netstore1_home/aubin.mugisha/orchestrator/`.

- **Model** (`generator_gold/`, 32 questions, labeled evidence given directly): Qwen3-VL-8B,
  Gemma-4-12B, Qwen3.8-27B and Gemma-4-31B all cover 98% of the rubric points, so we use
  the fastest, **Qwen3-VL-8B** (8.5 s per answer).
- **Evidence is the main loss:** with the labeled evidence 98% of rubric points are covered;
  with the evidence the Orchestrator keeps, 79%. Most of the gap is relevant items that
  retrieval never found, not items the relevance judge dropped.
- **Search depth** (`topk_confirm/`, 100 new questions): 10 items per source instead of 5 raises
  coverage from 0.882 to 0.919. The live setting is still 5.

## Files

| File | What it does |
| --- | --- |
| `generate_answer.py` | Load the model once, then answer each `select_evidence` result |
