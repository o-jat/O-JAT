"""JSON-only checks of the real 8B rollout persistence and merge code.

All generation is a literal response from a JSON fixture. No configuration
probe, model identity inspection, media decoding, subprocess or network call is
performed. This module is designed to run inside the mock harness's safety guard.
"""
from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gu_sft import rollout as runner
from gu_sft import tool_backend
from gu_sft.merge_rollouts import merge


FIXTURE = Path(__file__).resolve().parents[1] / 'tests/fixtures/mock_eval/persistence.json'


def run_persistence_checks(output_dir, test_dir, rows, fixture_path=None):
    """Exercise actual ``run_locked`` on a few rows; return a JSON report.

    ``output_dir`` must be absent or empty. ``test_dir`` and ``rows`` are the
    same bundle/initial prompts used by the calling mock harness. Real media
    paths may be present in metadata, but these checks never open the media.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Persistence mock output must be empty; use a fresh directory')
    fixture_source = Path(fixture_path) if fixture_path is not None else FIXTURE
    fixture = json.loads(fixture_source.read_text())
    if fixture.get('schema_version') != 1 or fixture.get('simulation_only') is not True:
        raise ValueError('Invalid persistence mock fixture')
    selected = rows[:fixture['questions_to_check']]
    if len(selected) < 2:
        raise ValueError('Persistence checks require at least two selected questions')
    indices = (fixture['interrupt_at_question_index'], fixture['generation_error_at_question_index'])
    if any(type(i) is not int or not 0 <= i < len(selected) for i in indices):
        raise ValueError('Persistence fixture index is outside the selected questions')
    # Validate the fixture with the production parser before any scenario runs.
    for row in selected:
        kind, _ = runner.parse_action(fixture['policy_response'], len(runner.question_options(row)))
        if kind != 'answer':
            raise ValueError('Persistence fixture must produce an early final answer')
    runner.atomic_json(output / 'input.json', dict(
        simulation_only=True, fixture=fixture, fixture_path=str(fixture_source.resolve()),
        fixture_sha256=runner.sha256(fixture_source),
        test_dir=str(Path(test_dir).resolve()), question_ids=[r['question_id'] for r in selected]))

    checks = []
    events = []
    settings = {'simulation_only': True, 'visual_input': 'JSON metadata; no images decoded'}
    tools_config = {'simulation_only': True, 'keep_artifacts': False}
    model = {'simulation_only': True, 'name': 'MOCK-8B-policy-from-JSON'}
    real_rollout = runner.rollout
    base_backend = tool_backend.ProcessToolBackend

    def marked_rollout(*args, **kwargs):
        result = real_rollout(*args, **kwargs)
        result['simulation_only'] = True
        return result

    class NoToolBackend(base_backend):
        def call(self, name, arguments):
            raise AssertionError('Persistence fixture unexpectedly requested a tool')

    def args_for(resume=False):
        return SimpleNamespace(test_dir=str(test_dir), allow_shared_gpu=False,
            max_turns=fixture['max_turns'], max_new_tokens=fixture['max_new_tokens'],
            question_timeout_seconds=0, max_wall_seconds=0, resume=resume,
            model='MOCK-8B-policy-from-JSON', policy_device='CPU-MOCK-NO-MODEL', tool_gpu='')

    def invoke(path, policy, *, resume=False, chosen=None, change=None):
        path.mkdir(parents=True, exist_ok=True)
        args = args_for(resume)
        if change:
            for key, value in change.items():
                setattr(args, key, value)
        captured = io.StringIO()
        with redirect_stdout(captured), patch.object(runner, 'Policy', policy), \
             patch.object(runner, 'tools_identity', return_value={'simulation_only': True}), \
             patch.object(runner, 'rollout', marked_rollout), \
             patch.object(tool_backend, 'ProcessToolBackend', NoToolBackend):
            try:
                runner.run_locked(args, selected if chosen is None else chosen, settings,
                                  tools_config, model, path)
            finally:
                events.append(dict(output_directory=str(path), resume=resume,
                                   messages=captured.getvalue().splitlines()))

    def check(name, condition, **details):
        checks.append(dict(id=name, passed=bool(condition), **details))

    def read(path):
        return json.loads(path.read_text())

    # A scheduler interruption is a BaseException, not a terminal failed record.
    calls = Counter()
    initializations = []
    interrupted = []
    interrupt_id = selected[fixture['interrupt_at_question_index']]['question_id']

    class InterruptPolicy:
        def __init__(self, *args):
            initializations.append('mock')

        def __call__(self, row):
            qid = row['question_id']
            calls[qid] += 1
            if qid == interrupt_id and not interrupted:
                interrupted.append(qid)
                raise runner.RunInterrupted('MOCK scheduler interruption from JSON fixture')
            return fixture['policy_response']

    interruption_dir = output / 'interruption'
    invoke(interruption_dir, InterruptPolicy)
    first_id = selected[0]['question_id']
    first_path = interruption_dir / 'records' / (first_id + '.json')
    first_hash = runner.sha256(first_path)
    progress = read(interruption_dir / 'progress.json')
    check('interruption_leaves_current_question_unfinished',
          not progress['complete'] and not (interruption_dir / 'records' / (interrupt_id + '.json')).exists(),
          progress=progress, interrupted_question=interrupt_id)
    invoke(interruption_dir, InterruptPolicy, resume=True)
    progress = read(interruption_dir / 'progress.json')
    check('resume_retries_only_unfinished_questions',
          progress['complete'] and calls[first_id] == 1 and calls[interrupt_id] == 2
          and runner.sha256(first_path) == first_hash
          and all(calls[r['question_id']] == 1 for r in selected if r['question_id'] not in (first_id, interrupt_id)),
          policy_call_counts=dict(calls), progress=progress)
    before_calls, before_initializations = dict(calls), len(initializations)
    invoke(interruption_dir, InterruptPolicy, resume=True)
    check('completed_resume_performs_zero_inference',
          dict(calls) == before_calls and len(initializations) == before_initializations,
          policy_initializations=len(initializations))
    rejected = False
    try:
        invoke(interruption_dir, InterruptPolicy, resume=True,
               change={'max_new_tokens': fixture['max_new_tokens'] + 1})
    except ValueError as exc:
        rejected = 'differs from saved run' in str(exc)
    check('changed_resume_provenance_rejected_before_generation',
          rejected and dict(calls) == before_calls and len(initializations) == before_initializations)

    # Ordinary generation errors are terminal per-question records in the
    # existing runner; a subsequent resume must not silently re-evaluate them.
    terminal_calls = Counter()
    failure_id = selected[fixture['generation_error_at_question_index']]['question_id']

    class FailurePolicy:
        def __init__(self, *args):
            pass

        def __call__(self, row):
            qid = row['question_id']
            terminal_calls[qid] += 1
            if qid == failure_id:
                raise RuntimeError(fixture['generation_error_message'])
            return fixture['policy_response']

    failure_dir = output / 'terminal_generation_error'
    invoke(failure_dir, FailurePolicy)
    failure_path = failure_dir / 'records' / (failure_id + '.json')
    failure_record = read(failure_path)
    failure_hash = runner.sha256(failure_path)
    invoke(failure_dir, FailurePolicy, resume=True)
    check('terminal_generation_error_is_preserved_on_resume',
          failure_record['stop_reason'] == 'generation_error'
          and failure_record['simulation_only'] is True
          and terminal_calls[failure_id] == 1 and runner.sha256(failure_path) == failure_hash
          and read(failure_dir / 'progress.json')['complete'],
          policy_call_counts=dict(terminal_calls), terminal_stop_reason=failure_record['stop_reason'])

    # Use disjoint actual run manifests for the small selected prefix. When the
    # caller supplies all 168 questions, this explicitly exercises partial merge.
    class FinalPolicy:
        def __init__(self, *args):
            pass

        def __call__(self, row):
            return fixture['policy_response']

    merge_dir = output / 'merge'
    invoke(merge_dir / 'shard-0', FinalPolicy, chosen=selected[::2])
    invoke(merge_dir / 'shard-1', FinalPolicy, chosen=selected[1::2])
    rejected = False
    try:
        merge(merge_dir, test_dir, allow_partial=True)
    except ValueError as exc:
        rejected = 'Simulated records' in str(exc)
    check('production_merge_rejects_simulated_records', rejected)
    merged_path = merge(merge_dir, test_dir, allow_partial=True, allow_simulation=True)
    merged = [json.loads(line) for line in merged_path.read_text().splitlines()]
    summary = read(merged_path.with_suffix('.summary.json'))
    check('explicit_mock_merge_keeps_disjoint_records_and_marks_cost_unmeasured',
          {r['question_id'] for r in merged} == {r['question_id'] for r in selected}
          and len(merged) == len(selected) and all(r.get('simulation_only') is True for r in merged)
          and summary.get('simulation_only') is True and summary.get('question_gpu_hours') is None,
          selected_records=len(selected), merged_records=len(merged), partial_merge=True)

    # The genuine ProcessToolBackend.close() removed only attempt work trees;
    # records/traces and other diagnostics remain available for inspection.
    attempts = list(output.glob('*/attempts/*/*')) + list(output.glob('merge/shard-*/attempts/*/*'))
    check('attempt_cleanup_preserves_trace_and_record_evidence',
          bool(attempts) and all(not (p / 'work').exists() and (p / 'trace.jsonl').exists() for p in attempts),
          attempts_checked=len(attempts))
    report = dict(passed=all(c['passed'] for c in checks), simulation_only=True,
                  model_loaded=False, gpu_used=False, questions_used=len(selected), checks=checks)
    runner.atomic_json(output / 'execution-events.json', dict(simulation_only=True, events=events))
    runner.atomic_json(output / 'report.json', report)
    return report
