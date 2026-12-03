"""Check evidence, optionally search once more, and prepare the final draft.

The caller supplies the initial retrieval. This module controls follow-up
searches; it does not implement a retriever or select a modality.
"""
from copy import deepcopy

from .evidence.organize_evidence import RETRIEVAL_FIELDS, organize_evidence
from .judging.check_coverage import manifest
from .judging.grounding import normalized
from .prepare import prepare_output, prepare_results


def merge_retrieval(original, follow_up):
    """Append new cells without rewriting source records or existing citation order."""
    organize_evidence(original)
    organize_evidence(follow_up)
    if original['routing']['route'] != ['table'] or follow_up['routing']['route'] != ['table']:
        raise ValueError('Follow-up retrieval is limited to tables')
    combined = deepcopy(original)
    target = combined['modalities']['table']
    incoming = follow_up['modalities']['table']
    if incoming['status'] not in {'complete', 'partial'}:
        raise ValueError('Follow-up table search did not return usable results')
    for key in ('corpus_sha256', 'index_manifest_sha256', 'cell_model', 'cell_representation'):
        old, new = target['provenance'].get(key), incoming['provenance'].get(key)
        if old is not None and new is not None and old != new:
            raise ValueError(f'Follow-up changed retrieval assets: {key}')
    def identity(cell):
        return (cell['table_id'], cell['cell_id'])
    def source_content(cell):
        return {key: value for key, value in cell.items() if key not in RETRIEVAL_FIELDS}
    known = {identity(cell): cell for cell in target['evidence']}
    contexts = target.setdefault('table_context', {})
    added = 0
    for cell in incoming['evidence']:
        uid = identity(cell)
        old_context = contexts.get(cell['table_id'])
        new_context = incoming.get('table_context', {}).get(cell['table_id'])
        if old_context is not None and new_context is not None and old_context != new_context:
            raise ValueError(f'Follow-up changed source context: {cell["table_id"]}')
        if uid in known:
            if source_content(known[uid]) != source_content(cell):
                raise ValueError(f'Follow-up returned conflicting source content for {uid}')
            continue
        target['evidence'].append(deepcopy(cell))
        known[uid] = cell
        if new_context is not None:
            contexts[cell['table_id']] = deepcopy(new_context)
        added += 1
    target['errors'].extend(deepcopy(incoming['errors']))
    combined['status'] = target['status'] = ('partial' if target['errors'] or
        target['status'] == 'partial' or incoming['status'] == 'partial' else 'complete')
    if 'native' in target:
        target['native']['cells'] = deepcopy(target['evidence'])
        target['native']['status'] = target['status']
        target['native']['evidence_combination'] = 'append_only_follow_up'
    return combined, added


def finish(package, assessor):
    """Draft only once, after the final evidence decision; never upgrade coverage."""
    evidence = organize_evidence(package['retrieval'])
    package.update(prepare_output(evidence, package['assessment'], assessor))
    return package


def _run_follow_up(current, assessor, search):
    """Try one search and keep the earlier package if the new evidence fails.

Return the chosen package, the search-attempt record, and the stopping reason.
Requirements are fixed before searching so a retry cannot change the question.
"""
    retrieval = current['retrieval']
    assessment = current['assessment']
    query = assessment['follow_up_query']
    frozen_requirements = manifest(assessment['coverage'])
    attempt = {'query': query, 'status': 'error', 'cells': 0, 'added_cells': 0}
    try:
        query_id = str(retrieval.get('query_id') or 'question') + '.follow_up'
        follow_up = search(query, query_id=query_id)
        attempt['retrieval'] = deepcopy(follow_up)
        attempt['status'] = follow_up['status']
        attempt['cells'] = len(follow_up['modalities'].get('table', {}).get('evidence', []))
        merged, added = merge_retrieval(retrieval, follow_up)
        attempt['added_cells'] = added
        if not added:
            return current, attempt, 'no_new_evidence'

        updated = prepare_results(merged, assessor, draft=False, requirements=frozen_requirements)
        if updated['assessment']['status'] != 'complete':
            attempt['error'] = updated['assessment'].get('error', 'Follow-up evidence could not be assessed')
            assessment['limitations'].append(
                'Follow-up evidence could not be assessed; the earlier valid assessment was retained.')
            return current, attempt, 'audit_error'

        if updated['assessment']['sufficiency'] == 'sufficient':
            stop = 'sufficient'
        elif updated['assessment']['conflicts']:
            stop = 'conflicting_evidence'
        else:
            stop = 'retry_exhausted'
        return updated, attempt, stop
    except Exception as error:
        attempt.update(status='error', error=f'{type(error).__name__}: {error}')
        return current, attempt, 'retry_error'


def orchestrate_retrieval(retrieval, assessor=None, search=None):
    """Audit the first results, decide whether to retry, then draft once.

Baseline, legacy judging, and failed audits cannot start a follow-up search.
Passing no search callback also prevents live retrieval in recorded-result mode.
"""
    current = prepare_results(retrieval, assessor, draft=False)
    attempts = [{'query': retrieval['query'], 'status': retrieval['status'],
                 'cells': len(current['generator_input']['evidence']), 'added_cells': 0,
                 'retrieval': deepcopy(retrieval)}]
    assessment = current['assessment']
    query = assessment.get('follow_up_query', '')

    if assessor is None:
        stop = 'baseline'
    elif assessment['status'] != 'complete':
        stop = 'audit_error'
    elif not assessment.get('audit_version'):
        stop = 'retry_unavailable'
    elif assessment['sufficiency'] == 'sufficient':
        stop = 'sufficient'
    elif assessment.get('conflicts'):
        stop = 'conflicting_evidence'
    elif search is None:
        stop = 'retry_unavailable'
    elif not query:
        stop = 'no_follow_up_query'
    elif normalized(query) == normalized(retrieval['query']):
        stop = 'duplicate_query'
    else:
        current, attempt, stop = _run_follow_up(current, assessor, search)
        attempts.append(attempt)

    current['workflow'] = {'attempts': attempts, 'retry_used': len(attempts) > 1,
                           'stop_reason': stop, 'max_follow_up_searches': 1}
    return finish(current, assessor)
