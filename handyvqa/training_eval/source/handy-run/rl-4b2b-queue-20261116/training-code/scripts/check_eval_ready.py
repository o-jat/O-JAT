"""Check the explicitly configured validation mode before formal submission."""
import json
import os
from pathlib import Path
import statistics

from gu_sft.rollout import atomic_json, load_test_prompts, parse_action, sha256
from gu_sft.data import question_options
from gu_sft.smoke_tools import signature


def main():
    root = Path(os.environ['EVAL_ROOT'])
    config = json.loads(Path(os.environ['TOOLS_CONFIG']).read_text())
    current = signature(os.environ['MODEL_PATH'], config, os.environ['TEST_DIR'])
    mode = os.environ.get('VALIDATION_MODE', 'gpu')
    if mode == 'direct':
        # Explicitly selected direct evaluation. Signature construction above
        # verifies model/tool identities; the real runner performs preflight.
        print(json.dumps(dict(validation_mode='direct', gpu_execution_verified=False,
                              note='Direct evaluation selected; no smoke test requested'), indent=2))
        return
    if mode == 'mock':
        report = json.loads(Path(os.environ['MOCK_REPORT']).read_text())
        budgets = dict(max_turns=int(os.environ['MAX_TURNS']), max_new_tokens=int(os.environ['MAX_NEW_TOKENS']),
                       question_timeout_seconds=int(os.environ['QUESTION_TIMEOUT_SECONDS']))
        repo = Path(__file__).resolve().parents[1]
        if (report.get('passed') is not True or report.get('simulation_only') is not True
                or report.get('signature') != current or report.get('budgets') != budgets
                or report.get('questions') != len(load_test_prompts(os.environ['TEST_DIR']))
                or report.get('shards') != int(os.environ['NUM_SHARDS'])
                or not report.get('validation_code_sha256')
                or any(sha256(repo/name) != digest for name,digest in report['validation_code_sha256'].items())):
            raise ValueError('Missing, failed or stale local mock validation')
        print(json.dumps(dict(validation_mode='mock', passed=True, gpu_execution_verified=False,
                              questions=report['questions'],
                              note='User-selected local workflow validation; GPU execution and cost remain unmeasured'),indent=2))
        return
    if mode not in ('gpu', 'gpu-smoke'):
        raise ValueError('VALIDATION_MODE must be direct, mock, gpu or gpu-smoke')
    report = json.loads((root / 'tool-smoke-report.json').read_text())
    continue_responses = os.environ.get('RESPONSE_ERROR_POLICY', 'stop') == 'continue'
    response_failure = (continue_responses and report.get('passed') is False
                        and report.get('failure_kind') == 'response_format'
                        and report.get('evaluation_may_continue') is True and bool(report.get('error')))
    if report.get('simulation_only') or report['signature'] != current or (not report['passed'] and not response_failure):
        raise ValueError('Missing, failed or stale GPU tool smoke evidence')
    if not response_failure and set(report.get('tools', {})) != {'recog', 'caption', 'track'}:
        raise ValueError('GPU smoke did not exercise all tools')
    if not response_failure and report.get('stage2_visual_verified') is not True:
        raise ValueError('GPU smoke did not verify the stage-2 visual/native-format interface')
    if not response_failure and report.get('structured_state_bridge_verified') is not True:
        raise ValueError('GPU smoke did not verify visual structured-state construction and training summary conversion')
    if mode == 'gpu-smoke':
        path = root / 'gpu-smoke-policy-path.json'
        policy_dir = Path(json.loads(path.read_text())['path']).resolve()
        if policy_dir.parent != root.resolve() or not policy_dir.name.startswith('gpu-smoke-policy-'):
            raise ValueError('Unexpected smoke policy output directory')
        run = json.loads((policy_dir / 'run.json').read_text())
        progress = json.loads((policy_dir / 'progress.json').read_text())
        if (run['model'] != current['model'] or run['tools_identity'] != current['tools']
                or run['prompts_sha256'] != current['prompts'] or run['code_sha256'] != current['runner']
                or run['max_turns'] != int(os.environ['MAX_TURNS'])
                or run['max_new_tokens'] != int(os.environ['MAX_NEW_TOKENS'])
                or run['question_timeout_seconds'] != int(os.environ['QUESTION_TIMEOUT_SECONDS'])
                or run['question_ids'] != [report['question_id']]
                or progress.get('complete') is not True):
            raise ValueError('Incomplete or mismatched GPU policy smoke')
        record = json.loads((policy_dir/'records'/f"{report['question_id']}.json").read_text())
        if continue_responses:
            require_completed_smoke_record(record)
        else:
            require_clean_smoke_record(record)
        policy_parse_failures = sum(e.get('failure_kind') == 'response_format' for e in record.get('trace', []))
        clean_execution = not response_failure and record.get('valid') is True and not policy_parse_failures
        result = dict(validation_mode='gpu-smoke', passed=clean_execution,
                      evaluation_may_continue=True, response_error_policy='continue' if continue_responses else 'stop',
                      gpu_execution_verified=clean_execution,
                      policy_steps_with_parse_failures=policy_parse_failures,
                      tool_smoke_error=report.get('error'), policy_error=record.get('error'),
                      stage2_visual_verified=report.get('stage2_visual_verified', False),
                      structured_state_bridge_verified=report.get('structured_state_bridge_verified', False),
                      policy_questions=1, tools_verified=list(report['tools']),
                      policy_elapsed_seconds=record['elapsed_seconds'],
                      tool_seconds={k:v['seconds'] for k,v in report['tools'].items()},
                      note='Functional check only; one question is not a throughput benchmark')
        atomic_json(root/'gpu-smoke-validation.json', result)
        print(json.dumps(result,indent=2))
        return
    pilot = json.loads((root / 'pilot/run.json').read_text())
    if (pilot['model'] != current['model'] or pilot['tools_identity'] != current['tools']
            or pilot['prompts_sha256'] != current['prompts'] or pilot['code_sha256'] != current['runner']
            or pilot['max_turns'] != int(os.environ['MAX_TURNS'])
            or pilot['max_new_tokens'] != int(os.environ['MAX_NEW_TOKENS'])
            or pilot['question_timeout_seconds'] != int(os.environ['QUESTION_TIMEOUT_SECONDS'])):
        raise ValueError('Pilot provenance/budgets differ from the requested evaluation')
    selected = json.loads(Path(os.environ['PILOT_IDS']).read_text())
    if set(pilot['question_ids']) != set(selected):
        raise ValueError('Pilot question selection differs')
    records = [json.loads((root / 'pilot/records' / (qid + '.json')).read_text()) for qid in selected]
    if any(r['stop_reason'] in ('generation_error', 'question_timeout') for r in records):
        raise ValueError('Pilot contains infrastructure errors/timeouts; investigate before formal evaluation')
    elapsed = [r['elapsed_seconds'] for r in records]
    result = dict(pilot_questions=len(records), valid_final_answers=sum(r['valid'] for r in records),
                  tool_errors=sum('tool_error' in e for r in records for e in r.get('trace', [])),
                  mean_seconds=statistics.mean(elapsed), max_seconds=max(elapsed),
                  projected_question_gpu_hours=2*len(load_test_prompts(os.environ['TEST_DIR']))*statistics.mean(elapsed)/3600,
                  projection_excludes_startup_queue_idle_and_interrupted_attempts=True)
    atomic_json(root / 'pilot-resource-report.json', result)
    print(json.dumps(result, indent=2))
    if result['tool_errors']:
        raise ValueError('Pilot has tool errors; inspect traces before formal evaluation')


def require_clean_smoke_record(record):
    if (record.get('simulation_only') or record.get('valid') is not True
            or record.get('stop_reason') != 'final_answer' or record.get('error')
            or not record.get('trace')
            or any(any(k in event for k in ('tool_error','generation_error','format_error'))
                   for event in record['trace'])):
        raise ValueError('GPU policy smoke did not reach a clean, valid final answer')
    # Re-parse the generated text using the scorer's contract. Saved success
    # flags alone cannot establish that extraction and option bounds are valid.
    try:
        options = question_options(record)
        if not options:
            raise ValueError('Missing question options')
        kind, answer = parse_action(record.get('response', ''), len(options))
        if (kind != 'answer' or answer != record.get('prediction')
                or record['trace'][-1].get('response') != record['response']
                or record['trace'][-1].get('action') != answer):
            raise ValueError('Final answer differs from saved prediction or trace')
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f'GPU policy smoke final-answer verification failed: {exc}') from exc


def require_completed_smoke_record(record):
    """Allow scored response failures; never label them a clean smoke success."""
    if record.get('simulation_only') or not record.get('trace'):
        raise ValueError('Missing real policy execution evidence')
    if any('generation_error' in e or ('tool_error' in e and e.get('failure_kind') != 'response_format')
           for e in record['trace']):
        raise ValueError('Policy smoke contains execution errors, not just response-format failures')
    if record.get('stop_reason') == 'final_answer':
        # Recoverable policy formatting errors may precede a valid final answer.
        cleaned = dict(record, trace=[{k: v for k, v in e.items() if k != 'format_error'}
                                      for e in record['trace']])
        cleaned['trace'] = [{k:v for k,v in e.items() if k != 'tool_error' or e.get('failure_kind') != 'response_format'}
                            for e in cleaned['trace']]
        require_clean_smoke_record(cleaned)
        return
    if (record.get('valid') is not False or not record.get('error')
            or record.get('stop_reason') not in ('tool_response_error', 'turn_limit')):
        raise ValueError('Policy smoke did not finish with an answer or a recorded response failure')
    if record['stop_reason'] == 'tool_response_error' and (
            record.get('failure_kind') != 'response_format'
            or not any(e.get('failure_kind') == 'response_format' and e.get('tool_error')
                       for e in record['trace'])):
        raise ValueError('Missing response-format failure evidence')


if __name__ == '__main__':
    main()
