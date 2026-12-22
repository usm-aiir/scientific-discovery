# Answer generation

Writes the answer to a question from the items the Orchestrator kept, citing each one as
[E1], [E2], ...

```
question ──► router ──► Orchestrator (keeps the useful items) ──► generation ──► answer with citations
```

This is a first, simple version: one model call per question, with no planning and no
follow-up searches.

## Try it

One question, from search to answer:

```bash
python -m Orchestrator.select_evidence --query "How does REGEN compare with MAGVIT-v2 on DAVIS 2019?" --output selected.json
python -m generation.generate_answer --input selected.json --output answer.jsonl
```

The first run downloads the answer model (Qwen3-VL-8B, 17 GB) from Hugging Face into `HF_HOME`
(see the root README's Setup); later runs reuse it. `--model` takes another Hugging Face id or a model folder.

For many questions, give the generator a `.jsonl` file instead, with one Orchestrator result
per line (`select_evidence --input packages.jsonl --output selected.jsonl`). To make
`packages.jsonl` for the Val questions, run
`python -m Orchestrator.evaluation.build_judge_set --output <new folder>`; it saves the file there.

The model loads on `cuda:0`; `--device cuda:1` picks another GPU, and `--device auto` spreads
a large model over all GPUs.

## How it works

1. The model (Qwen3-VL-8B) is shown the question and every kept item: tables and paragraphs
   as text, figures as images with their caption.
2. It is told to answer only from those items, cite an item after each statement, and say
   which part of the question the items don't cover.
3. Each answer is saved with the ids it cites. A citation that points to no kept item is
   listed under `bad_citations`.

## Current status

Small Val samples so far; runs and scripts are in `/mnt/netstore1_home/aubin.mugisha/orchestrator/`.
Answers were scored by Gemma-4-12B against a list of points a good answer should cover. That
scorer agreed well with labels written by Claude, which no person has checked yet.

- **Model:** four models all covered 98% of the points when given the right evidence, so we
  use the fastest, Qwen3-VL-8B (about 8 seconds per answer).
- **The evidence is the main limit:** with the labeled evidence, 98% of points are covered;
  with what the system actually finds and keeps, 79%. Most of the gap is relevant items the
  search never found.
- **Searching deeper helps:** taking 10 items per source instead of 5 raised coverage from
  88% to 92% on 100 new questions. The live setting is still 5.
