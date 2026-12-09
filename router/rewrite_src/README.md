# Query reformulation (experiment)

**Question:** do we find better results if Gemma first rewrites the question, or splits it into smaller questions?
**Status:** the pipeline does not use this yet. On Val so far (table and text), it does **not** help.

## Files

| File | What it does |
|---|---|
| `reformulate.py` | Prompts, examples (taken from Train), checks on Gemma's answer |
| `llm.py` | Runs Gemma in batches (greedy, bf16, one GPU) |
| `fusion.py` | Merges several ranked lists into one (reciprocal rank fusion) |
| `generate.py` | Asks Gemma once for every Val question and saves the answers |
| `evaluate.py` | Searches with the saved answers and scores them |
| `gemma.py` | Downloads and loads the pinned Gemma (the Orchestrator uses it too) |

## How it works

There are two modes:

- **rewrite**: Gemma writes one cleaner query that replaces the question.
- **decompose**: Gemma splits the question into sub-questions and tags each one as table, figure or text.
  A simple question comes back unchanged.

Example:

> *How does Model A work, and what are its limitations?*
> → "How does Model A work?" (text) + "What are the limitations of Model A?" (text)

In decompose mode, the **original question is always searched too**. The ranked lists are then
merged with reciprocal rank fusion (k = 60).

**Checks:** each Gemma answer must be valid JSON, add no new numbers, and keep every name, number,
symbol, quoted phrase and "not" from the question. If a check fails, we use the original question.

## What we compare

The router is skipped, so only the queries change.

| Arm | Queries searched |
|---|---|
| `original` | the question (what the pipeline does today) |
| `rewrite` | the rewrite only |
| `tagged_equal` | the question + the sub-questions tagged for this source |
| `all_equal` | the question + all sub-questions |
| `tagged_anchored`, `all_anchored` | same as above, but the question has weight 1 and each of the n sub-questions has weight 1/n |

The *anchored* arms exist because with equal weights, two sub-questions that agree can outvote the question.

- Table: fuse the top 10 of each query, then rerank the best 10 **with the original question**.
- Text and figure: fuse the top 100 of each query.

**Success rule (fixed before running):**
- on Mixed questions, recall@5 is better than `original` (95% bootstrap interval above 0), **and**
- no single-source set loses more than 0.01 nDCG@5.

The best arm is picked on Val. Only that arm runs on Test, once.

## Results on Val (table + text; figure pending)

nDCG@5, 250 questions per set:

| Question set → source | `original` | `all_equal` | Best arm |
|---|---:|---:|---:|
| Table → table | 0.901 | 0.898 | 0.899 |
| Mixed → table | 0.723 | **0.741** | 0.741 (`all_equal`) |
| Paragraph → text | 0.599 | 0.576 | 0.581 (`all_anchored`) |
| Mixed → text | 0.513 | 0.478 | 0.494 (`rewrite`) |

- Splitting helps table search on Mixed questions but hurts text search, so **no arm passes the rule**.
- All the losses come from questions that were split.
- Main cause: fusing 100-deep text lists favours paragraphs that show up in every list
  over a paragraph that one query ranked first. Also, some sub-questions lose context.
- Next to try: fuse only the top 10 of each list, or keep each paragraph's best score.

Full numbers: `results/reformulation_val_20261209_190435/eval_table_text_20261209_192730/metrics.json`.

## Run it

From `router/`:

```bash
# 0. Download Gemma once (~16 GB, no GPU needed)
python -m rewrite_src.gemma --download

# 1. Ask Gemma about every Val question (~16 GB on one GPU)
python -m rewrite_src.generate --device cuda:1 --limit 8      # quick look first
python -m rewrite_src.generate --device cuda:1
python -m rewrite_src.generate --resume results/reformulation_val_<time>   # continue after a stop

# 2. Score every arm (figure needs the figure index)
python -m rewrite_src.evaluate results/reformulation_val_<time> --sources table text
```

Outputs:
- `generate` writes a new folder, `results/reformulation_val_<time>/`, with Gemma's answers (`reformulations.jsonl`),
  the settings (`protocol.json`) and counts (`summary.json`). It never runs on Test.
- `evaluate` writes a new `eval_<sources>_<time>/` folder inside it, with `metrics.json` and the top 10 per question (`traces.jsonl`).

## Background reading

- Rewriting with an LLM helps weak retrievers but can hurt strong fine-tuned ones
  ([Weller et al., 2024](https://arxiv.org/abs/2309.08541)). This is why we keep the original question.
- Splitting hurts first-stage search but helps reranking ([Yin et al., 2026](https://arxiv.org/abs/2606.08577)).
  This is why the table reranker reads the original question.
- Searching each sub-question and merging the results:
  [Ammann et al., 2025](https://arxiv.org/abs/2507.00355), [RQ-RAG](https://arxiv.org/abs/2404.00610),
  [RAG-Fusion](https://arxiv.org/abs/2402.03367). Sending each sub-question to its own source:
  [Mixture-of-Retrieval Experts](https://arxiv.org/abs/2505.22095).
