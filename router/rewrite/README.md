# Query rewriting (experiment)

**The question we asked:** do the searches find better results if an LLM (Gemma) first
rewrites the question, or splits it into smaller questions?

**Answer so far:** no. On Val (tables and text) no version passed our success rule, so the
live system does not use this.

## How it works

Gemma is used in one of two ways:

- **rewrite**: it writes one cleaner query that replaces the question.
- **decompose**: it splits the question into smaller questions and says which source (table,
  figure or text) each one should go to. A simple question comes back unchanged.

> *How does Model A work, and what are its limitations?*
> → "How does Model A work?" (text) + "What are the limitations of Model A?" (text)

When a question is split, the original question is still searched too, and all the result
lists are merged into one. Gemma's reply is checked before use: if it drops or changes a
name, number or "not" from the question, we use the original question instead.

We compared six ways of searching ("arms"), from the original question alone to the question
plus every sub-question; `evaluate.py` lists them. The success rule was fixed before any run:
better results on questions that need several sources, and no real loss on the others.

## What's in the folder

| | |
|---|---|
| `reformulate.py` | what we ask Gemma, and the checks on its reply |
| `llm.py`, `gemma.py` | download and run Gemma |
| `generate.py` | ask Gemma once about every Val question, and save the replies |
| `evaluate.py` | search with the saved replies and score each arm |
| `fusion.py` | merge several result lists into one |

## Run it

```bash
python -m router.rewrite.gemma --download                     # once, about 16 GB
python -m router.rewrite.generate --device cuda:1 --limit 8   # a quick look at a few questions
python -m router.rewrite.generate --device cuda:1             # all Val questions
python -m router.rewrite.evaluate router/results/reformulation_val_<time> --sources table text
```

`generate` prints the folder it wrote; pass that folder to `evaluate`.

## Results on Val

nDCG@5, 250 questions per set (figures not run yet):

| Questions → source | Original question | Question + all sub-questions |
|---|---:|---:|
| Table questions → tables | 0.901 | 0.898 |
| Mixed questions → tables | 0.723 | **0.741** |
| Paragraph questions → text | 0.599 | 0.576 |
| Mixed questions → text | 0.513 | 0.478 |

- Splitting helps table search on mixed questions but hurts text search.
- All the losses come from questions that were split. The likely cause: merging long text
  lists favours paragraphs that appear in every list over the one paragraph a sub-question
  found first. Some sub-questions also lose context.
- Next to try: merge only the top 10 of each list, or keep each paragraph's best score.

## Background reading

- Rewriting with an LLM helps weak searches but can hurt strong fine-tuned ones
  ([Weller et al., 2024](https://arxiv.org/abs/2309.08541)). This is why we keep the original question.
- Splitting hurts the first search but helps reranking ([Yin et al., 2026](https://arxiv.org/abs/2606.08577)).
  This is why the table reranker reads the original question.
- Searching each sub-question and merging the results:
  [Ammann et al., 2025](https://arxiv.org/abs/2507.00355), [RQ-RAG](https://arxiv.org/abs/2404.00610),
  [RAG-Fusion](https://arxiv.org/abs/2402.03367). Sending each sub-question to its own source:
  [Mixture-of-Retrieval Experts](https://arxiv.org/abs/2505.22095).
