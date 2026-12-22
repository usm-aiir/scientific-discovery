# Scientific Discovery

A system that answers questions about scientific papers using their tables, figures and text.
It finds the parts of the papers that help answer the question, keeps the useful ones, and
writes an answer that cites each one.

## How a question flows through the system

```
question ──► router ──► table search  ─┐
                   ├──► figure search ─┼──► Orchestrator ──► generation ──► answer with citations
                   └──► text search   ─┘
```

1. **Router** decides which sources could hold the answer (tables, figures, text or a mix)
   and searches them.
2. **Table, figure and text search** each return their best matches from the whole paper collection.
3. **Orchestrator** reads every match and keeps the ones that really help, numbered E1, E2, ...
4. **Generation** writes the answer from the kept items and cites them as [E1], [E2], ...

## The parts

| Folder | What it does | Read more |
|---|---|---|
| `router/` | picks the sources and runs the searches | [router/README.md](router/README.md) |
| `table_retrieval/` | finds tables | [table_retrieval/README.md](table_retrieval/README.md) |
| `figure_retrieval/` | finds figures by looking at the images | [figure_retrieval/README.md](figure_retrieval/README.md) |
| `text_retrieval/` | finds paragraphs | [text_retrieval/README.md](text_retrieval/README.md) |
| `Orchestrator/` | keeps the relevant items | [Orchestrator/README.md](Orchestrator/README.md) |
| `generation/` | writes the answer | [generation/README.md](generation/README.md) |
| `shared/` | code several parts use: downloading the saved models | |
| `tests/` | runs one question through the whole system with the real models | [below](#tests) |
| `scrapers/`, `query_generator/`, `bin/` | older tools that collected the papers and wrote the first questions | [below](#data-collection-tools) |

Each part only talks to its neighbors: the searches know nothing about routing or answers,
and the Orchestrator never calls a search directly; it asks the router.

## Setup

You need Conda and an NVIDIA GPU. From the repository folder:

```bash
bash setup.sh                  # once: creates the table-retrieval environment
conda activate table-retrieval
```

All library versions are in `requirements.txt`.

Then tell Hugging Face where to keep downloaded models. Your home folder is too small, so use
your netstore folder (add this line to your `~/.bashrc`):

```bash
export HF_HOME=/mnt/netstore1_home/<your user>/HF
```

## Get the models

Models are not in git. On the lab server the live system already uses the copies in
`/mnt/netstore1_home/aubin.mugisha/`, so you can skip this step. On another machine, download
our fine-tuned models from the GitHub releases:

```bash
python -m router.assets download            # router model and routing data
python -m table_retrieval.assets download   # table index and reranker
python -m figure_retrieval.assets download  # fine-tuned figure model
python -m text_retrieval.assets download    # fine-tuned paragraph model
```

The judge (Gemma-4-12B, 23 GB) and the answer model (Qwen3-VL-8B, 17 GB) are public models:
they download from Hugging Face the first time you run the Orchestrator or the generator. If
Hugging Face asks you to accept a model's license, do it on the model's page and run `hf auth login` once.

Two search files are too big for GitHub and stay on the lab server:

| | Where |
|---|---|
| Figure index (25 GB) | `/mnt/netstore1_home/aubin.mugisha/figure_retrieval/colqwen_revised_v1_index_int8` |
| Paragraph vectors (5 GB) | `/mnt/netstore1_home/aubin.mugisha/text_retrieval/embedding_cache/` (the folder named in `router/settings.json`) |

## Try it

Search for one question and see what each source found:

```bash
python -m router.search --query "How does REGEN compare with MAGVIT-v2 on DAVIS 2019?" --output result.json
```

Go all the way to an answer: search and keep the relevant items, then write the answer:

```bash
python -m Orchestrator.select_evidence --query "How does REGEN compare with MAGVIT-v2 on DAVIS 2019?" --output selected.json
python -m generation.generate_answer --input selected.json --output answer.jsonl
```

The GPUs each part uses are set in `router/settings.json` and `Orchestrator/settings.json`;
the answer model uses `cuda:0` unless you add `--device cuda:1`.

## Data

The papers, questions and labels are in Behrooz's folder, `/mnt/netstore1_home/behrooz.mansouri/SciDis`.
We use the revised questions in `SciDis_Queries_Revised/`, split into Train, Val and Test.

Two rules for everyone:

- Tune and choose models on **Val**. Run **Test** only once, for final numbers.
- Write every new run to a **new folder**; never overwrite an earlier result.

## Tests

Each part has a `tests/` folder. They check the things that are easy to break and hard to
notice: ids that must match the labels, scores, which items are kept, citations, and model
downloads. They use small made-up examples, so they need no models, data or GPU, and all of
them run in about 15 seconds:

```bash
python -m pytest                          # everything
python -m pytest router/tests             # one part
```

Run them before you commit. To check a new machine's setup with the real models, run one
question through the whole system (about 10 minutes, needs one free GPU):

```bash
python -m pytest -m gpu
CUDA_VISIBLE_DEVICES=1 python -m pytest -m gpu    # if someone else is using GPU 0
```

## Data collection tools

These collected figures and tables from arXiv papers and wrote the first questions. They are
not part of the live system and use their own environment (`bash bin/install --tools`).

```bash
bin/run_figure_scrape 24 10        # figures, captions and metadata for October 2024
bin/run_table_scrape 24 10         # tables for October 2024
bin/run_figure_sample 24 10        # a sample of 200 figures across arXiv categories
bin/run_table_sample 24 10         # a sample of 200 tables
bin/run_query_gen ...              # write a question for each figure with Gemma (see the script)
```

Add `--max-papers 5` to try a scrape on a few papers.
