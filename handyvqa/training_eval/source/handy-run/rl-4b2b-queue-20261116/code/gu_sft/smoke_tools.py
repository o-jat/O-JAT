"""Force each real tool once to test infrastructure; this is not a policy score."""
import argparse
import json
from pathlib import Path
import time
import signal

from .rollout import atomic_json, load_test_prompts, model_identity, tools_identity, sha256
from .tool_backend import ProcessToolBackend
from TubeletGraph.vlm_response import is_parse_failure, parse_failure, diagnostic_parse_failures


def signature(model, config, test_dir):
    return dict(model=model_identity(model), tools=tools_identity(config),
                prompts=sha256(Path(test_dir) / 'test_prompts.jsonl'),
                runner={name: sha256(Path(__file__).with_name(name)) for name in
                        ('rollout.py', 'tool_backend.py', 'tool_worker.py', 'vision.py', 'infer.py', 'data.py')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('test-dir', 'model', 'tools-config', 'output-dir', 'tool-gpu'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--question-id')
    p.add_argument('--timeout-seconds', type=int, default=0, help='Whole tool check deadline; 0 disables')
    p.add_argument('--continue-on-response-error', action='store_true',
                   help='Record model-format failures without blocking the evaluation')
    args = p.parse_args()
    if args.timeout_seconds < 0:
        p.error('Timeout must be nonnegative')
    rows = load_test_prompts(args.test_dir)
    row = next(r for r in rows if r['question_id'] == args.question_id) if args.question_id else rows[0]
    config = json.loads(Path(args.tools_config).read_text())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    backend = ProcessToolBackend(config, row, out, args.tool_gpu)
    report = dict(passed=False, question_id=row['question_id'], scope='forced_tool_smoke_not_evaluation',
                  signature=signature(args.model, config, args.test_dir), tools={}, parse_failures=[])
    def expired(signum, frame):
        raise TimeoutError('GPU tool smoke deadline exceeded')
    old_alarm = signal.signal(signal.SIGALRM, expired)
    signal.alarm(args.timeout_seconds)
    try:
        for name, arguments in (('segment', {'num_scan_frames': 5}), ('narrate', None), ('track', {'fps': 3})):
            if arguments is None:
                recognized = report['tools']['segment']['observation']
                arguments = {'objects': recognized if isinstance(recognized, list) else []}
            start = time.monotonic()
            try:
                observation = backend.call(name, arguments)
            except Exception as exc:
                if not args.continue_on_response_error or getattr(exc, 'failure_kind', None) != 'response_format':
                    raise
                observation = parse_failure(name, [d.get('path', '') for d in getattr(exc, 'diagnostics', [])])
            report['tools'][name] = dict(seconds=time.monotonic()-start, observation=observation)
            report['parse_failures'].extend(observation.get('parse_failures', []) if isinstance(observation, dict) else [])
            if is_parse_failure(observation):
                report['tools'][name]['status'] = 'failure'
                report['parse_failures'].append(observation)
                continue
            if name == 'track':
                audit = json.loads((out / 'tool-003-track.query.json').read_text())
                if (audit.get('protocol') != 'state'
                        or len(audit.get('images', [])) != 8 or not audit.get('attempts')
                        or any(a.get('image_count') != 8 or not a.get('has_pixel_values')
                               or a.get('model_path') != config['track_model'] for a in audit['attempts'])):
                    raise ValueError('track smoke did not verify eight visual inputs and native output')
                report['track_visual_verified'] = bool(audit.get('passed'))
                if not audit.get('passed'):
                    if not args.continue_on_response_error:
                        raise ValueError('track native response did not parse')
                    report['parse_failures'].append(audit['failure'])
                bridge_path = out / 'tool-003-track.query.structured-query.json'
                bridge = json.loads(bridge_path.read_text())
                if (not bridge.get('passed') or bridge.get('required_image_count') != 8
                        or not bridge.get('attempts')
                        or any(a.get('image_count') != 8 or not a.get('has_pixel_values')
                               or a.get('model_path') != config['qwen_model'] for a in bridge['attempts'])):
                    raise ValueError('Structured-state construction did not verify visual/general-model execution')
                from .tool_worker import state_observation
                converted = json.loads((out / 'tool-003-track.query.structured-state.json').read_text())
                if {k:v for k,v in observation.items() if k != 'parse_failures'} != state_observation(converted['structured_state']):
                    raise ValueError('Policy observation differs from the training summary conversion')
                report['structured_state_bridge_verified'] = True
            if name == 'segment' and not observation:
                raise ValueError('Recognition returned no objects; cannot validate tracking')
        report['parse_failures'].extend(diagnostic_parse_failures(
            [str(path) for pattern in ('*.vlm', '*.state-change') for path in out.glob(pattern)]))
        report['passed'] = not report['parse_failures']
        if report['parse_failures']:
            report.update(error='One or more parsing steps failed; remaining steps were executed.',
                          failure_kind='response_format', evaluation_may_continue=args.continue_on_response_error)
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['failed_tool'] = name
        report['failure_kind'] = getattr(exc, 'failure_kind', 'execution')
        report['diagnostics'] = getattr(exc, 'diagnostics', [])
        if args.continue_on_response_error and report['failure_kind'] == 'response_format':
            report['evaluation_may_continue'] = True
            print('Tool smoke response failed; saved diagnostics; continuing evaluation as configured.', flush=True)
        else:
            raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_alarm)
        backend.close()
        atomic_json(out / 'report.json', report)


if __name__ == '__main__':
    main()
