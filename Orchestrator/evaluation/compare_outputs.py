"""Compare evidence preparation with and without an LLM assessment."""

import argparse
from collections import Counter
from copy import deepcopy
import json
import re
from pathlib import Path
import statistics
from time import perf_counter

from router.routing.data import evaluation_coverage, file_hash, load_records, write_json

from ..judging import assess_evidence, check_coverage, grounding, propose_answer, run_gemma
from ..judging.run_gemma import GemmaAssessor, load_settings
from ..evidence.organize_evidence import organize_evidence
from ..prepare import output_directory, prepare_results, read_results

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VALIDATION = ROOT.parent / 'router' / 'data' / 'Val.json'
REVIEW_SUFFICIENCY = ('sufficient', 'partial', 'insufficient')
SUFFICIENCY = (*REVIEW_SUFFICIENCY, 'unknown')
EVIDENCE_ROLES = {'supporting', 'context', 'rejected'}


def select_results(results, validation, limit=None):
    """Match each saved retrieval to its original validation question."""
    if not isinstance(results, list) or not results:
        raise ValueError('Input must contain saved retrieval results')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('limit must be positive')
    questions = {record['router_id']: record for record in validation}
    indexed = {}
    for result in results:
        if not isinstance(result, dict):
            raise ValueError('Every retrieval result must be an object')
        query_id = result.get('query_id')
        if not isinstance(query_id, str) or query_id not in questions:
            raise ValueError(f'Retrieval query_id is not in Val: {query_id}')
        if query_id in indexed:
            raise ValueError(f'Duplicate retrieval query_id: {query_id}')
        if result.get('query') != questions[query_id]['query']:
            raise ValueError(f'Retrieval question differs from Val: {query_id}')
        indexed[query_id] = result
    selected = [indexed[row['router_id']] for row in validation if row['router_id'] in indexed]
    return selected if limit is None else selected[:limit]


def load_reviews(path, known_ids, citation_ids=None):
    """Read separate reviewer decisions without adding them to model inputs."""
    if path is None:
        return {}
    rows = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(rows, list):
        raise ValueError('Reviews must be a JSON list')
    indexed = {}
    required = {'query_id', 'sufficiency', 'conflict', 'reviewer'}
    for row in rows:
        if (not isinstance(row, dict) or not required <= set(row)
                or set(row) - required - {'evidence_roles'}):
            raise ValueError('Each review needs query_id, sufficiency, conflict and reviewer')
        query_id = row['query_id']
        if not isinstance(query_id, str) or query_id not in known_ids or query_id in indexed:
            raise ValueError('Review IDs must be unique and belong to Val')
        if row['sufficiency'] not in REVIEW_SUFFICIENCY or type(row['conflict']) is not bool:
            raise ValueError('Review sufficiency or conflict is invalid')
        if not isinstance(row['reviewer'], str) or not row['reviewer'].strip():
            raise ValueError('Each review needs a reviewer name or identifier')
        if 'evidence_roles' in row:
            roles = row['evidence_roles']
            if (not isinstance(roles, dict) or not roles
                    or any(not isinstance(cid, str) or not re.fullmatch(r'E[1-9][0-9]*', cid)
                           or not isinstance(role, str) or role not in EVIDENCE_ROLES
                           for cid, role in roles.items())):
                raise ValueError('Review evidence_roles needs citation IDs and valid evidence roles')
            if (citation_ids is not None and query_id in citation_ids
                    and not set(roles) <= set(citation_ids[query_id])):
                raise ValueError('Review evidence_roles contains a citation absent from frozen sources')
        indexed[query_id] = row
    return indexed


def source_records(retrieval):
    """List original records in the selected modality order."""
    records = []
    for modality in retrieval['routing']['route']:
        result = retrieval['modalities'].get(modality, {})
        records.extend((modality, record) for record in result.get('evidence', []))
    return records


def valid_proposal(package, citation_ids):
    """Check proposal references and keep internal generation details out of public inputs."""
    proposal = package.get('proposed_answer')
    if not isinstance(proposal, dict) or proposal.get('status') not in ('complete', 'error', 'not_run'):
        return False
    relevant = set(package['assessment'].get('relevant_citation_ids', []))
    if not relevant <= citation_ids:
        return False
    try:
        propose_answer.validate_proposal({key: proposal[key] for key in ('statements', 'uncertainties')}, relevant)
        public = {key: proposal[key] for key in propose_answer.empty_proposal()}
    except (KeyError, TypeError, ValueError):
        return False
    return package['generator_input'].get('proposed_answer') == public


def valid_citations(package):
    """Check citation IDs and source coordinates without judging semantic support."""
    generator = package['generator_input']
    items = generator['evidence']
    citations = generator['citations']
    ids = [item['citation_id'] for item in items]
    if (any(not isinstance(value, str) or not value for value in ids)
            or len(ids) != len(set(ids)) or set(ids) != set(citations)):
        return False
    for item in items:
        locator = citations[item['citation_id']]
        if not isinstance(locator, dict) or locator.get('modality') != item['modality']:
            return False
        for key in ('paper_id', 'evidence_id', 'source_id', 'table_id', 'cell_id', 'row', 'column', 'figure_id',
                    'subfigure_id', 'document_id', 'chunk_id', 'page', 'section',
                    'start_offset', 'end_offset', 'bounding_box', 'image_path'):
            if key in item['content'] and locator.get(key) != item['content'][key]:
                return False
        if ('paper_id' not in item['content'] and 'paper_id' in item['context']
                and locator.get('paper_id') != item['context']['paper_id']):
            return False
    assessment = package['assessment']
    references = list(assessment.get('relevant_citation_ids', []))
    for group in assessment.get('groups', []):
        references.extend(group['citation_ids'])
    for conflict in assessment.get('conflicts', []):
        references.extend(conflict['citation_ids'])
    return set(references) <= set(citations) and valid_proposal(package, set(citations))


def compare_packages(retrieval, baseline, assessed):
    """Verify that both versions retain the original evidence and citation mapping."""
    original = source_records(retrieval)
    checks = {'source_evidence_count': len(original)}
    for name, package in (('baseline', baseline), ('assessed', assessed)):
        generator = package['generator_input']
        actual = [(item['modality'], item['content']) for item in generator['evidence']]
        checks[name + '_unchanged_records'] = sum(left == right for left, right in zip(original, actual))
        contexts_match = all(
            item['context'] == retrieval['modalities']['table'].get('table_context', {}).get(
                item['content'].get('table_id'), {})
            for item in generator['evidence'] if item['modality'] == 'table')
        checks[name + '_preserves_evidence'] = (
            actual == original and contexts_match and package['retrieval'] == retrieval)
        checks[name + '_preserves_question_and_route'] = (
            generator['question'] == retrieval['query']
            and generator['route'] == retrieval['routing']['route']
            and generator['retrieval_status'] == retrieval['status'])
        checks[name + '_valid_citations'] = valid_citations(package)
    checks['same_evidence_and_context'] = (
        baseline['generator_input']['evidence'] == assessed['generator_input']['evidence'])
    checks['same_citation_mapping'] = (
        baseline['generator_input']['citations'] == assessed['generator_input']['citations'])
    checks['passed'] = all(checks[name] for name in (
        'baseline_preserves_evidence', 'assessed_preserves_evidence',
        'baseline_preserves_question_and_route', 'assessed_preserves_question_and_route',
        'baseline_valid_citations', 'assessed_valid_citations',
        'same_evidence_and_context', 'same_citation_mapping'))
    return checks


def latency_summary(values):
    """Report preparation latency with explicit sample counts."""
    if not values:
        return {'count': 0, 'mean_seconds': None, 'median_seconds': None}
    return {'count': len(values), 'mean_seconds': statistics.mean(values),
            'median_seconds': statistics.median(values)}


def score_evidence_roles(traces, reviews):
    """Score only explicitly human-labeled roles; unlabeled sources are not gold."""
    reviewed = [trace for trace in traces
                if trace['query_id'] in reviews and reviews[trace['query_id']].get('evidence_roles')]
    correct = cells = exact_questions = missing = duplicates = extras = 0
    missing_audits = failed_assessments = malformed_records = 0
    for trace in reviewed:
        expected = reviews[trace['query_id']]['evidence_roles']
        assessment = trace.get('assessed', {}).get('assessment', {})
        completed = assessment.get('status') == 'complete'
        failed_assessments += not completed
        records = assessment.get('evidence_roles')
        if not isinstance(records, list) or not records:
            missing_audits += 1
            records = []
        predicted, occurrences = {}, Counter()
        for record in records:
            if isinstance(record, dict) and isinstance(record.get('citation_id'), str):
                occurrences[record['citation_id']] += 1
            if (not isinstance(record, dict) or not isinstance(record.get('citation_id'), str)
                    or not isinstance(record.get('role'), str) or record['role'] not in EVIDENCE_ROLES):
                malformed_records += 1
                continue
            predicted.setdefault(record['citation_id'], []).append(record['role'])
        # Partial human annotation is supported: extra model IDs are reported,
        # not assigned invented gold labels or penalized in role accuracy.
        extras += len(set(occurrences) - set(expected))
        question_correct = 0
        for cid, role in expected.items():
            actual = predicted.get(cid, [])
            cells += 1
            missing += not actual
            duplicates += occurrences[cid] > 1
            matched = completed and occurrences[cid] == 1 and actual == [role]
            correct += matched
            question_correct += matched
        exact_questions += question_correct == len(expected)
    return {
        'role_reviewed_questions': len(reviewed),
        'role_unreviewed_questions': len(traces) - len(reviewed),
        'role_reviewed_cells': cells,
        'role_correct_cells': correct,
        'role_incorrect_cells': cells - correct,
        'role_accuracy_on_reviewed_cells': correct / cells if cells else None,
        'role_questions_all_reviewed_cells_correct': exact_questions,
        'role_question_exact_match_rate': exact_questions / len(reviewed) if reviewed else None,
        'role_missing_model_cells': missing,
        'role_duplicate_model_cells': duplicates,
        'role_unlabeled_extra_model_cells': extras,
        'role_missing_audit_questions': missing_audits,
        'role_failed_assessment_questions': failed_assessments,
        'role_malformed_model_records': malformed_records,
        'role_score_scope': ('Only explicitly reviewed citation roles enter accuracy denominators. '
                             'Missing, duplicate, or failed-assessment predictions are incorrect; '
                             'unlabeled extra model citation roles are reported separately.'),
    }


def score_reviews(traces, reviews):
    """Compare completed assessments with the available reviewer decisions."""
    reviewed = [trace for trace in traces if trace['query_id'] in reviews]
    completed = [trace for trace in reviewed
                 if trace.get('assessed', {}).get('assessment', {}).get('status') == 'complete']
    confusion = {actual: dict.fromkeys(SUFFICIENCY, 0) for actual in SUFFICIENCY}
    correct, conflicts_correct, false_sufficient, not_sufficient = 0, 0, 0, 0
    for trace in completed:
        expected = reviews[trace['query_id']]
        assessment = trace['assessed']['assessment']
        predicted = assessment['sufficiency']
        confusion[expected['sufficiency']][predicted] += 1
        correct += predicted == expected['sufficiency']
        conflicts_correct += bool(assessment['conflicts']) == expected['conflict']
        if expected['sufficiency'] != 'sufficient':
            not_sufficient += 1
            false_sufficient += predicted == 'sufficient'
    return {
        'reviewed_questions': len(reviewed), 'completed_reviewed_assessments': len(completed),
        'failed_or_unrun_reviewed_assessments': len(reviewed) - len(completed),
        'unreviewed_questions': len(traces) - len(reviewed),
        'sufficiency_correct': correct,
        'sufficiency_accuracy_on_completed_reviews': correct / len(completed) if completed else None,
        'conflict_accuracy_on_completed_reviews': conflicts_correct / len(completed) if completed else None,
        'false_sufficient_count': false_sufficient,
        'reviewed_not_sufficient_completed_count': not_sufficient,
        'false_sufficient_rate_given_not_sufficient': (
            false_sufficient / not_sufficient if not_sufficient else None),
        'sufficiency_confusion_matrix': confusion,
        'confusion_matrix_axes': 'rows are reviewer decisions; columns are model decisions',
        **score_evidence_roles(traces, reviews),
    }


def summarize(traces, reviews):
    """Keep evidence integrity checks separate from reviewer-based quality scores."""
    statuses = Counter(trace.get('assessed', {}).get('assessment', {}).get('status', 'error')
                       for trace in traces)
    completed = [trace for trace in traces
                 if trace.get('assessed', {}).get('assessment', {}).get('status') == 'complete']
    proposals = Counter(trace.get('assessed', {}).get('proposed_answer', {}).get('status', 'error')
                        for trace in traces)
    proposal_errors = proposals.get('error', 0)
    proposal_skips = sum(
        trace.get('assessed', {}).get('assessment', {}).get('status') == 'complete'
        and trace.get('assessed', {}).get('proposed_answer', {}).get('status') == 'not_run'
        for trace in traces)
    structural_passes = sum(trace.get('checks', {}).get('passed', False) for trace in traces)
    errors = sum(
        'error' in trace
        or trace.get('assessed', {}).get('assessment', {}).get('status') == 'error'
        or trace.get('assessed', {}).get('proposed_answer', {}).get('status', 'error') == 'error'
        or (trace.get('assessed', {}).get('assessment', {}).get('status') == 'complete'
            and trace.get('assessed', {}).get('proposed_answer', {}).get('status') == 'not_run')
        for trace in traces)
    success = (bool(traces) and structural_passes == len(traces)
               and len(completed) == len(traces) and proposals.get('complete', 0) == len(traces))
    evidence_count = sum(trace.get('checks', {}).get('source_evidence_count', 0) for trace in traces)
    return {
        'status': 'completed' if success else 'completed_with_errors',
        'questions': len(traces), 'structural_checks_passed': structural_passes,
        'all_evidence_and_citations_preserved': bool(traces) and structural_passes == len(traces),
        'source_evidence_records': evidence_count,
        'baseline_unchanged_records': sum(trace.get('checks', {}).get('baseline_unchanged_records', 0)
                                          for trace in traces),
        'assessed_unchanged_records': sum(trace.get('checks', {}).get('assessed_unchanged_records', 0)
                                          for trace in traces),
        'assessment_status_counts': dict(statuses),
        'proposal_status_counts': dict(proposals), 'proposal_errors': proposal_errors,
        'unexpected_proposal_skips': proposal_skips, 'errors': errors,
        'sufficiency_counts_on_completed_assessments': dict(Counter(
            trace['assessed']['assessment']['sufficiency'] for trace in completed)),
        'completed_assessments_with_conflicts': sum(bool(trace['assessed']['assessment']['conflicts'])
                                                   for trace in completed),
        'baseline_latency': latency_summary([trace['baseline_seconds'] for trace in traces
                                             if 'baseline_seconds' in trace]),
        'assessed_latency': latency_summary([trace['assessed_seconds'] for trace in traces
                                             if 'assessed_seconds' in trace]),
        'review_scores': score_reviews(traces, reviews),
        'interpretation': ('Integrity checks establish source preservation and valid citation mappings. '
                           'Without reviewer labels, sufficiency and conflict counts are descriptive only. '
                           'Proposals are unverified drafts; this run does not measure answer quality '
                           'or semantic citation support.'),
    }


def check_unchanged(sources, hashes):
    """Refuse a successful result if a frozen input changes during the run."""
    for name, path in sources.items():
        if file_hash(path) != hashes[name]:
            raise ValueError(f'Input changed during evaluation: {path}')


def run_comparison(selected, assessor, output):
    """Save each baseline and assessed package using the same retrieval results."""
    traces = []
    with (output / 'traces.jsonl').open('x', encoding='utf-8') as stream:
        for retrieval in selected:
            frozen = deepcopy(retrieval)
            trace = {'query_id': frozen['query_id']}
            try:
                started = perf_counter()
                trace['baseline'] = prepare_results(deepcopy(frozen))
                trace['baseline_seconds'] = perf_counter() - started
                started = perf_counter()
                trace['assessed'] = prepare_results(deepcopy(frozen), assessor=assessor)
                trace['assessed_seconds'] = perf_counter() - started
                trace['checks'] = compare_packages(frozen, trace['baseline'], trace['assessed'])
            except Exception as error:
                trace.update(error=str(error), error_type=type(error).__name__)
            stream.write(json.dumps(trace, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            traces.append(trace)
            status = trace.get('assessed', {}).get('assessment', {}).get('status', 'error')
            proposal = trace.get('assessed', {}).get('proposed_answer', {}).get('status', 'error')
            print(f"{retrieval['query_id']}: assessment {status}; proposal {proposal}", flush=True)
    return traces


def main(argv=None):
    """Freeze validation retrieval results and compare the two preparation paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Saved retrieval JSON or JSONL')
    parser.add_argument('--reviews', type=Path, help='Separate reviewer decisions in JSON')
    parser.add_argument('--validation-file', type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument('--config', type=Path, default=ROOT / 'settings.json')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--output', type=Path, help='New output folder')
    args = parser.parse_args(argv)
    output = args.output
    if output is not None and output.exists():
        parser.error('Output exists; choose a new folder')
    if args.limit is not None and args.limit < 1:
        parser.error('limit must be positive')
    if 'test' in args.validation_file.name.lower():
        parser.error('Use a validation file for this comparison')
    sources = {'retrieval_input': args.input, 'validation': args.validation_file,
               'settings': args.config, 'assessor_code': Path(assess_evidence.__file__),
               'proposal_code': Path(propose_answer.__file__), 'model_code': Path(run_gemma.__file__),
               'coverage_audit_code': Path(check_coverage.__file__),
               'constraint_grounding_code': Path(grounding.__file__)}
    if args.reviews:
        sources['reviews'] = args.reviews
    try:
        hashes = {name: file_hash(path) for name, path in sources.items()}
        coverage, manifest_hash = evaluation_coverage(args.validation_file, 'Val')
        if manifest_hash:
            sources['validation_manifest'] = args.validation_file.parent / 'manifest.json'
            hashes['validation_manifest'] = manifest_hash
        validation = load_records(args.validation_file, 'Val')
        selected = select_results(read_results(args.input), validation, args.limit)
        for retrieval in selected:
            organize_evidence(retrieval)
        source_citations = {row['query_id']: set(organize_evidence(row)['citations']) for row in selected}
        reviews = load_reviews(args.reviews, {row['router_id'] for row in validation}, source_citations)
        settings = load_settings(args.config)
        check_unchanged(sources, hashes)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    try:
        output = output_directory(output, 'evidence_val')
    except OSError as error:
        parser.error(str(error))
    write_json(output / 'retrieval_inputs.json', selected)
    write_json(output / 'reviews.json', [reviews[row['query_id']] for row in selected
                                         if row['query_id'] in reviews])
    write_json(output / 'protocol.json', {
        'split': 'Val', 'count': len(selected), 'input_sha256': hashes,
        'input_files': {name: str(path.resolve()) for name, path in sources.items()},
        'review_coverage': coverage, 'settings': settings, 'assessment_prompt': assess_evidence.PROMPT,
        'proposal_prompt': propose_answer.PROMPT, 'coverage_audit_prompt': check_coverage.PROMPT,
        'selection': 'provided query IDs in original Val order; first N if limited',
        'conditions': ['original evidence without assessment', 'same evidence with LLM assessment and proposed answer'],
        'retrieval': 'frozen outputs; no retrieval or routing changes between conditions',
        'success': 'every source record and citation mapping preserved; assessments and proposals complete without errors',
        'quality': 'sufficiency/conflict and evidence-role quality require separate reviewer labels; no final answer generation',
        'latency': 'wall-clock preparation; assessed latency includes first model load and generation',
        'scope': 'before-generation evidence preparation; no answer or semantic citation quality claim',
    })
    summary = {'status': 'running', 'questions': len(selected)}
    write_json(output / 'summary.json', summary)
    try:
        assessor = GemmaAssessor(settings)
        traces = run_comparison(selected, assessor, output)
        summary = summarize(traces, reviews)
        check_unchanged(sources, hashes)
    except Exception as error:
        summary.update(status='error', error=str(error), error_type=type(error).__name__)
        raise
    finally:
        write_json(output / 'summary.json', summary)
        print(f"Evaluation: {summary['status']}; {output}", flush=True)
    return output

