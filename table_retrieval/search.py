"""Table search for one question: Stage 1 finds the tables, Stage 2 picks the best cells in them.

EvidencePipeline loads both stages once; the router uses it. settings.json says which saved
models to load and how many tables and cells to return.

    python -m table_retrieval.search "which model has the best F1 on SQuAD?"
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

from .cells.model import DEFAULT_MODEL
from .cells.search import create_pipeline
from .data import SCHEMA_VERSION, load_json, resolve_device
from .tables.search import RetrievalPipeline

# Released runtime settings, shared with run_batch.py.
DEFAULT_CONFIG = Path(__file__).with_name('settings.json')
# Required settings that must be present in the config file.
_FIELDS = {
    'stage1_index', 'stage2_checkpoint', 'stage2_max_length', 'device',
    'table_top_k', 'cell_top_k', 'table_source_dir',
}
_OPTIONAL_FIELDS = {'stage1_rerank'}

# Loads and validates runtime settings and resolves configured file paths.
def load_config(path=DEFAULT_CONFIG):
    path = Path(path).expanduser().resolve()
    values = load_json(path)
    if (not isinstance(values, dict) or not _FIELDS <= set(values) or
            set(values) - _FIELDS - _OPTIONAL_FIELDS):
        raise ValueError(f'Config requires: {", ".join(sorted(_FIELDS))}; optional: stage1_rerank')
    if type(values.get('stage1_rerank', False)) is not bool:
        raise ValueError('stage1_rerank must be a boolean.')
    for key in ('table_top_k', 'cell_top_k', 'stage2_max_length'):
        if type(values[key]) is not int or values[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    if values.get('stage1_rerank', False):
        from .tables.reranker import CANDIDATE_COUNT
        if values['table_top_k'] > CANDIDATE_COUNT:
            raise ValueError(f'Reranked table_top_k cannot exceed {CANDIDATE_COUNT}.')
    if not isinstance(values['device'], str) or not values['device'].strip():
        raise ValueError('device must be a nonempty string.')
    for key in ('stage1_index', 'stage2_checkpoint', 'table_source_dir'):
        value = values[key]
        if key == 'stage2_checkpoint' and value == DEFAULT_MODEL:
            continue
        if value is not None:
            values[key] = str((path.parent / value).resolve()) if not Path(value).is_absolute() else value
    return values

class EvidencePipeline:
    """Both stages, loaded once: search() goes from a question to tables and cells."""

    def __init__(self, retrieval, cell_retrieval):
        self.retrieval = retrieval
        self.cell_retrieval = cell_retrieval

    @classmethod
    def from_artifacts(cls, stage1_index, checkpoint, device='auto', *, stage2_max_length,
                       table_source_dir=None, stage1_rerank=False):
        """Load the table index, the optional reranker and the cell model."""
        device = resolve_device(device)
        retrieval_options = {'rerank': True} if stage1_rerank else {}
        retrieval = RetrievalPipeline.from_index(stage1_index, device, **retrieval_options)
        options = {'table_source_dir': table_source_dir} if table_source_dir is not None else {}
        cells = create_pipeline(checkpoint, device, max_length=stage2_max_length, **options)
        return cls(retrieval, cells)

    def configuration(self, table_top_k, cell_top_k):
        return dict(
            self.retrieval.provenance,
            **self.cell_retrieval.provenance,
            retriever='fusion',
            table_top_k=table_top_k,
            cell_top_k=cell_top_k,
            cell_selection='global_top_k',
        )

    def search(self, query, table_top_k, *, cell_top_k, query_id=None, stage1_query=None):
        """Return the Stage 1 tables and the top Stage 2 cells for a question.

        stage1_query lets the router search tables with a rewritten question
        while cells are still scored against the original one.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Enter a nonempty question.')
        if stage1_query is not None and (not isinstance(stage1_query, str) or not stage1_query.strip()):
            raise ValueError('stage1_query must be nonempty text when supplied.')
        started = perf_counter()
        candidates = self.retrieval.search(query if stage1_query is None else stage1_query, table_top_k)
        tables_retrieved = perf_counter()
        evidence = self.cell_retrieval.rank(query, candidates, cell_top_k)
        finished = perf_counter()
        result = dict(
            schema_version=SCHEMA_VERSION,
            query_id=str(query_id) if query_id is not None else None,
            query=query.strip(),
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            configuration=self.configuration(table_top_k, cell_top_k),
            timings={
                'stage1_seconds': tables_retrieved - started,
                'stage2_seconds': finished - tables_retrieved,
                'total_seconds': finished - started,
            },
            status=evidence['status'],
            tables=evidence['tables'],
            cells=evidence['cells'],
            errors=evidence['errors'],
        )
        if stage1_query is not None:
            result['retrieval_queries'] = {'stage1': stage1_query, 'stage2': query}
        return result


# Builds the full Stage 1 and Stage 2 retrieval pipeline from config.
def build_pipeline(config):
    """Initialize both models once from the configured, completed artifacts."""
    options = {'stage1_rerank': True} if config.get('stage1_rerank', False) else {}
    return EvidencePipeline.from_artifacts(
        stage1_index=config['stage1_index'],
        checkpoint=config['stage2_checkpoint'],
        stage2_max_length=config['stage2_max_length'],
        device=config['device'],
        table_source_dir=config['table_source_dir'],
        **options,
    )

# Runs one query through the configured retrieval pipeline and prints the result.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query', help='Natural-language question to search for')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='Retrieval settings (default: table_retrieval/settings.json)')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        result = build_pipeline(config).search(
            args.query, config['table_top_k'], cell_top_k=config['cell_top_k'])
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as error:
        parser.exit(1, f'Retrieval failed: {error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
