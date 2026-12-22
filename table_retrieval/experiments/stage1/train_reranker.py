"""Fine-tune the Stage 1 table reranker on the revised table questions.

Same plan as the text script: score the current system, fine-tune, score again.

1. Search: fusion (BM25 + BGE) finds the top --depth tables for every Train/Val question.
2. Baseline on Val: fusion Top-5, and the pretrained bge-reranker-v2-m3 reordering
   fusion's Top-10 (the released setup). Fusion Recall@10 is the ceiling for any reranker.
3. Fine-tune the reranker: each relevant (question, table) pair is trained against
   --group_size - 1 negatives, judged grade-0 tables first, then other fusion candidates.
   The checkpoint with the best Val nDCG@5 is kept.
4. Score the fine-tuned reranker on Val. Test is scored only with --test, for final numbers.

Scoring uses the live TableReranker on saved checkpoints, so the numbers match what the
pipeline would return. Relevance is grade >= 1, as in the other Stage 1 metrics.

    python -m table_retrieval.experiments.stage1.train_reranker --output <new folder>
"""
import argparse
import getpass
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

from table_retrieval.data import check_id, write_json
from table_retrieval.live.stage1.reranker import (CANDIDATE_COUNT, BASE_MODEL, BASE_REVISION,
                                                  MAX_LENGTH, TableReranker)
from table_retrieval.live.stage1.text import table_text
from .evaluate import load_queries, write_run
from .metrics import evaluate

REPO = Path(__file__).resolve().parents[3]
SCIDIS = Path(os.environ.get('SCIDIS_ROOT', '/mnt/netstore1_home/behrooz.mansouri/SciDis'))
QUERIES = Path(os.environ.get('SCIDIS_QUERIES', SCIDIS / 'SciDis_Queries_Revised'))


def netstore():
    """~/netstore1 on some machines (e.g. ant), /mnt/netstore1_home/<user> on others (e.g. turing)."""
    for cand in (Path.home() / 'netstore1', Path('/mnt/netstore1_home') / getpass.getuser()):
        if cand.is_dir():
            return cand
    return Path.home() / 'netstore1'


TABLE_QRELS = Path(os.environ.get('TABLE_QRELS_DIR', netstore() / 'scidis_revised' / 'table'))


def hm(seconds):
    """Format seconds as 1h05m."""
    minutes = int(seconds // 60)
    return f'{minutes // 60}h{minutes % 60:02d}m'


def save_progress(path, value):
    """Rewrite a file that grows during the run (metrics.json, history.json)."""
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def print_summary(metrics):
    """Print the comparison table, like the text script's final table."""
    rows = [('fusion', 'fusion (no reranker)'), ('reranker_pretrained', 'reranker pre-trained'),
            ('reranker_finetuned', 'reranker fine-tuned')]
    columns = ['ndcg@5', 'mrr', 'recall@5', 'recall@10', 'precision@5']
    for split in ('val', 'test'):
        if f'{split}_fusion' not in metrics:
            continue
        print(f"\n{'table ' + split.title() + ' (Top-5)':<26}" + ''.join(f'{c:>12}' for c in columns))
        for key, label in rows:
            if f'{split}_{key}' in metrics:
                values = metrics[f'{split}_{key}']
                print(f'{label:<26}' + ''.join(f'{values[c]:>12.4f}' for c in columns))
    if 'best_epoch' in metrics:
        print(f"(fine-tuned = epoch {metrics['best_epoch']}, chosen on Val nDCG@5; "
              'Recall@10 is the most any reranker of the Top-10 can reach)')


def load_grades(path):
    """Read qrels as {query_id: {table_id: grade}}, keeping grade 0."""
    grades = defaultdict(dict)
    for line in Path(path).read_text().splitlines():
        if line.strip():
            qid, _, uid, grade = line.split()
            grades[qid][uid] = int(grade)
    return dict(grades)


def search_split(pipeline, queries, depth):
    """Fusion Top-depth tables for every question: {query_id: [(table_id, score), ...]}."""
    hits = {}
    for position, query in enumerate(queries, 1):
        found = pipeline.search(query['query'], top_k=depth)
        hits[check_id(query['query_id'])] = [(c.table_id, c.retrieval_score) for c in found]
        if position % 250 == 0 or position == len(queries):
            print(f'  searched {position}/{len(queries)} questions', flush=True)
    return hits


def rerank_split(reranker, queries, fusion, corpus):
    """Reorder each question's fusion Top-10 with a reranker."""
    return {check_id(q['query_id']): reranker.rank(q['query'], fusion[check_id(q['query_id'])], corpus)
            for q in queries}


def score(run_dir, name, rankings, qrels_path, query_ids):
    """Save a run and return its Top-5 metrics (plus Recall@10 for the fusion ceiling)."""
    path = run_dir / f'{name}.run'
    write_run(path, rankings, name)
    metrics = evaluate(path, qrels_path, query_ids, k=5)
    metrics['recall@10'] = evaluate(path, qrels_path, query_ids, k=10)['recall@10']
    metrics.pop('queries_without_positive_judgments')
    return metrics


def build_groups(queries, grades, fusion, all_ids, group_size, seed):
    """One group per relevant (question, table): the positive first, then negatives.

    Negatives are judged grade-0 tables first (close but not answering), then fusion
    candidates not judged relevant, then random tables if a question has too few.
    """
    rng = random.Random(seed)
    groups = []
    for query in queries:
        qid = check_id(query['query_id'])
        judged = grades.get(qid, {})
        positives = [uid for uid, grade in judged.items() if grade >= 1]
        judged_negatives = [uid for uid, grade in judged.items() if grade == 0]
        fusion_negatives = [uid for uid, _ in fusion[qid] if uid not in judged]
        for positive in positives:
            rng.shuffle(judged_negatives)
            rng.shuffle(fusion_negatives)
            negatives = (judged_negatives + fusion_negatives)[:group_size - 1]
            while len(negatives) < group_size - 1:
                uid = rng.choice(all_ids)
                if uid not in judged and uid not in negatives:
                    negatives.append(uid)
            groups.append((query['query'], [positive] + negatives))
    rng.shuffle(groups)
    return groups


def train(args, groups, corpus, val, run_dir, metrics):
    """Fine-tune the cross-encoder; evaluate after every epoch and keep the best checkpoint."""
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    device = args.device if args.device != 'auto' else 'cuda'
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, torch_dtype=torch.float32).to(device)
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = len(groups) // args.accum
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup), total_steps)
    target = torch.zeros(1, dtype=torch.long, device=device)   # the positive is always first
    queries_val, qrels_val, ids_val, fusion_val, corpus_ = val

    best, history, step, started = -1.0, [], 0, time.time()
    print(f'Training: {len(groups)} groups of {args.group_size} tables, {total_steps} steps '
          f'({steps_per_epoch} per epoch x {args.epochs} epochs, {args.accum} groups per step)', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, loss_n = 0.0, 0
        for index, (query, uids) in enumerate(groups[:steps_per_epoch * args.accum], 1):
            inputs = tokenizer([query] * len(uids), [table_text(corpus[uid]) for uid in uids],
                               padding=True, truncation=True, max_length=args.max_length,
                               return_tensors='pt').to(device)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = model(**inputs).logits.float().reshape(1, -1)
            loss = torch.nn.functional.cross_entropy(logits, target) / args.accum
            loss.backward()
            loss_sum, loss_n = loss_sum + loss.item() * args.accum, loss_n + 1
            if index % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step == 1 or step % 50 == 0:
                left = (time.time() - started) / step * (total_steps - step)
                print(f'epoch {epoch} step {step}/{total_steps} loss={loss_sum / loss_n:.4f} '
                      f'lr={scheduler.get_last_lr()[0]:.2e} | {time.strftime("%H:%M")} '
                      f'elapsed {hm(time.time() - started)}, ~{hm(left)} of training left', flush=True)
                loss_sum, loss_n = 0.0, 0

        # Score this epoch exactly as the pipeline would: save it, load it with TableReranker.
        checkpoint = args.output / f'epoch_{epoch}'
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        reranker = TableReranker(device, model=str(checkpoint), batch_size=args.eval_batch_size)
        result = score(run_dir, f'val_reranker_epoch{epoch}',
                       rerank_split(reranker, queries_val, fusion_val, corpus_), qrels_val, ids_val)
        del reranker
        history.append({'epoch': epoch, **result})
        print(f'  Val after epoch {epoch}: nDCG@5={result["ndcg@5"]:.4f} '
              f'Recall@5={result["recall@5"]:.4f} MRR={result["mrr"]:.4f}', flush=True)
        if result['ndcg@5'] > best:
            best = result['ndcg@5']
            metrics['best_epoch'] = epoch
            print(f'  New best Val nDCG@5 = {best:.4f} (epoch {epoch})', flush=True)
        save_progress(args.output / 'history.json', history)
    return args.output / f'epoch_{metrics["best_epoch"]}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--output', type=Path, help='New output folder')
    parser.add_argument('--show', type=Path, help='Only print the summary table of a finished run folder')
    parser.add_argument('--index', type=Path, default=REPO / 'table_retrieval/model/index')
    parser.add_argument('--queries_dir', type=Path, default=QUERIES)
    parser.add_argument('--qrels_dir', type=Path, default=TABLE_QRELS,
                        help='T_-prefixed labels from figure_retrieval/prepare_revised_qrels.py --modality table')
    parser.add_argument('--depth', type=int, default=30, help='Fusion tables kept per question')
    parser.add_argument('--group_size', type=int, default=8, help='1 positive + this - 1 negatives')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--warmup', type=float, default=0.1)
    parser.add_argument('--accum', type=int, default=4, help='Groups per optimizer step')
    parser.add_argument('--max_length', type=int, default=1024,
                        help='Training length; scoring uses the reranker default of %d' % MAX_LENGTH)
    parser.add_argument('--eval_batch_size', type=int, default=8)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test', action='store_true', help='Also score Test (final numbers only)')
    parser.add_argument('--limit', type=int, default=None, help='First N questions per split, for a smoke test only')
    args = parser.parse_args(argv)
    if args.show:
        print_summary(json.loads((args.show / 'metrics.json').read_text()))
        return
    if args.output is None:
        parser.error('--output is required')
    if args.depth < CANDIDATE_COUNT:
        parser.error(f'--depth must be at least {CANDIDATE_COUNT}')

    import torch
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    run_dir = args.output / 'runs'
    run_dir.mkdir()
    splits = ['Train', 'Val'] + (['Test'] if args.test else [])
    paths = {s: (args.queries_dir / f'{s}_Table.json', args.qrels_dir / f'{s}_Table_qrels.tsv') for s in splits}
    for path in (p for pair in paths.values() for p in pair):
        if not path.is_file():
            parser.error(f'Not found: {path}')
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config['files'] = {s: [str(p) for p in pair] for s, pair in paths.items()}
    write_json(args.output / 'config.json', config)
    print(json.dumps(config, indent=2), flush=True)

    # 1. Fusion search for every split.
    from table_retrieval.live.stage1.pipeline import RetrievalPipeline
    pipeline = RetrievalPipeline.from_index(args.index, args.device)
    corpus = pipeline.corpus
    queries = {s: load_queries(paths[s][0])[:args.limit] for s in splits}
    ids = {s: [check_id(q['query_id']) for q in queries[s]] for s in splits}
    fusion = {}
    for split in splits:
        print(f'Fusion search, {split}...', flush=True)
        fusion[split] = search_split(pipeline, queries[split], args.depth)
    del pipeline
    torch.cuda.empty_cache()

    # 2. Baseline: fusion alone and the pretrained reranker.
    metrics = {}
    pretrained = TableReranker(args.device, model=BASE_MODEL, batch_size=args.eval_batch_size)
    for split in splits[1:]:
        qrels = paths[split][1]
        metrics[f'{split.lower()}_fusion'] = score(run_dir, f'{split.lower()}_fusion',
                                                   fusion[split], qrels, ids[split])
        print(f'Reranking {split} with the pretrained reranker...', flush=True)
        metrics[f'{split.lower()}_reranker_pretrained'] = score(
            run_dir, f'{split.lower()}_reranker_pretrained',
            rerank_split(pretrained, queries[split], fusion[split], corpus), qrels, ids[split])
        save_progress(args.output / 'metrics.json', metrics)
    del pretrained
    torch.cuda.empty_cache()
    print_summary(metrics)

    # 3. Fine-tune, choosing the epoch on Val.
    grades = load_grades(paths['Train'][1])
    groups = build_groups(queries['Train'], grades, fusion['Train'], sorted(corpus),
                          args.group_size, args.seed)
    best = train(args, groups, corpus,
                 (queries['Val'], paths['Val'][1], ids['Val'], fusion['Val'], corpus), run_dir, metrics)

    # 4. Final scores with the best checkpoint.
    tuned = TableReranker(args.device, model=str(best), batch_size=args.eval_batch_size)
    for split in splits[1:]:
        metrics[f'{split.lower()}_reranker_finetuned'] = score(
            run_dir, f'{split.lower()}_reranker_finetuned',
            rerank_split(tuned, queries[split], fusion[split], corpus), paths[split][1], ids[split])
    save_progress(args.output / 'metrics.json', metrics)
    print(f'Best checkpoint: {best}   All numbers: {args.output / "metrics.json"}')
    print_summary(metrics)


if __name__ == '__main__':
    main()
