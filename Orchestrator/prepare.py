"""Organize, judge, and package evidence for live questions or saved batches.

prepare_results processes one retrieval result. The command-line entry point
reads a saved batch and writes a new results folder without running searches.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from router.routing.data import file_hash, write_json
from .judging.assess_evidence import assess_evidence
from .judging.run_gemma import GemmaAssessor, SETTINGS, load_settings
from .evidence.organize_evidence import organize_evidence, prepare_generator_input
from .judging.propose_answer import propose_answer
from .judging.check_coverage import audit_evidence, readiness

ROOT = Path(__file__).resolve().parent


def read_results(path):
    """Read router outputs saved as a JSON list or one JSON object per line."""
    path = Path(path)
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.jsonl':
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        records = json.loads(text)
        records = [records] if isinstance(records, dict) else records
    if not isinstance(records, list) or not records or any(not isinstance(r, dict) for r in records):
        raise ValueError('Input must contain at least one router retrieval result')
    return records


def prepare_output(evidence, assessment, assessor=None):
    """Build the draft and generator input from the same fixed assessment.

With no assessor, the evidence is packaged without a model drafting call.
Live workflow and saved-batch preparation share this output format.
"""
    proposal = propose_answer(evidence['query'], evidence, assessment, assessor)
    generator_input = prepare_generator_input(evidence['query'], evidence, assessment, proposal)
    generator_input['readiness'] = readiness(assessment)
    return {'proposed_answer': proposal, 'generator_input': generator_input}


def prepare_results(retrieval_results, assessor=None, *, draft=True, requirements=None):
    """Organize sources, choose one judging mode, and prepare the output.

The default settings enable the structured audit. Older custom assessors can
still use the legacy judge. Neither path starts a retrieval search here.
"""
    evidence = organize_evidence(retrieval_results)
    if getattr(assessor, 'audit_enabled', False):
        assessment = audit_evidence(evidence['query'], evidence, assessor, requirements)
    else:
        assessment = assess_evidence(evidence['query'], evidence, assessor)

    result = {'schema_version': '1.2', 'query_id': evidence['query_id'],
              'retrieval': deepcopy(retrieval_results), 'assessment': assessment}
    draft_assessor = assessor if draft else None
    result.update(prepare_output(evidence, assessment, draft_assessor))
    return result


def output_directory(output, name):
    """Create a new results folder without replacing earlier runs."""
    output = output or ROOT / 'results' / (
        name + '_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    return output


def main(argv=None):
    """Prepare a saved batch with Gemma, or use the original-evidence baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Saved router results, JSON or JSONL')
    parser.add_argument('--config', type=Path, default=SETTINGS)
    parser.add_argument('--baseline', action='store_true', help='Keep evidence without an LLM assessment')
    parser.add_argument('--output', type=Path, help='New output folder')
    args = parser.parse_args(argv)
    try:
        input_hash = file_hash(args.input)
        records = read_results(args.input)
        for record in records:
            organize_evidence(record)
        if file_hash(args.input) != input_hash:
            raise ValueError('Retrieval input changed while loading')
        config_hash = None if args.baseline else file_hash(args.config)
        settings = None if args.baseline else load_settings(args.config)
        if not args.baseline and file_hash(args.config) != config_hash:
            raise ValueError('Model settings changed while loading')
        output = output_directory(args.output, 'prepared')
        write_json(output / 'input.json', records)
        write_json(output / 'protocol.json', {
            'input': str(args.input.resolve()), 'input_sha256': input_hash,
            'settings': settings, 'config_sha256': config_hash,
            'baseline': args.baseline, 'count': len(records),
            'scope': 'evidence preparation before generation; no answer-quality claim',
        })
        assessor = None if args.baseline else GemmaAssessor(settings)
        summary = {'status': 'running', 'count': len(records), 'assessment_errors': 0,
                   'proposal_errors': 0, 'proposal_skips': 0}
        write_json(output / 'summary.json', summary)
        try:
            with (output / 'generator_inputs.jsonl').open('x', encoding='utf-8') as stream:
                for record in records:
                    result = prepare_results(record, assessor)
                    summary['assessment_errors'] += result['assessment']['status'] == 'error'
                    summary['proposal_errors'] += result['proposed_answer']['status'] == 'error'
                    summary['proposal_skips'] += (
                        not args.baseline and result['assessment']['status'] == 'complete'
                        and result['proposed_answer']['status'] == 'not_run')
                    stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
                    stream.flush()
            if file_hash(args.input) != input_hash:
                raise ValueError('Retrieval input changed during preparation')
            if not args.baseline and file_hash(args.config) != config_hash:
                raise ValueError('Model settings changed during preparation')
            errors = summary['assessment_errors'] + summary['proposal_errors'] + summary['proposal_skips']
            summary['status'] = 'completed_with_errors' if errors else 'completed'
        except Exception as error:
            summary.update(status='error', error=str(error), error_type=type(error).__name__)
            raise
        finally:
            write_json(output / 'summary.json', summary)
        print(f"{summary['status']}: {output}")
        if summary['status'] == 'completed_with_errors':
            parser.exit(1, 'Some model steps failed; the original evidence and errors were saved.\n')
        return output
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
