"""Run the real 168-question orchestration locally with mocked inference/tools."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from gu_sft import rollout as runner
from gu_sft import tool_backend
from gu_sft.evaluate_test import load_subset, score
from gu_sft.merge_rollouts import merge
from gu_sft.smoke_tools import signature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('test-dir', 'model', 'tools-config', 'output-dir'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--num-shards', type=int, default=12)
    p.add_argument('--max-turns', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--question-timeout-seconds', type=int, default=1800)
    a = p.parse_args()
    out = Path(a.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    runner.atomic_json(out/'MOCK_ONLY.json', dict(simulation_only=True, gpu_execution_verified=False))
    config = json.loads(Path(a.tools_config).read_text())
    rows = runner.load_test_prompts(a.test_dir)
    if not 0 < a.num_shards < len(rows):
        raise ValueError('Need multiple questions in at least one shard to check interruption/resume')
    real_signature = signature(a.model, config, a.test_dir)
    check = tool_backend.check_config(config)
    if not check['ready']:
        raise ValueError(check['missing'])
    assignments = {r['question_id']: i % 6 for i,r in enumerate(rows)}
    def tool(name, **arguments):
        return '<think>MOCK action</think><tool>' + json.dumps(dict(name=name, arguments=arguments)) + '</tool>'
    segment = tool('segment', num_scan_frames=5)
    narrate = tool('narrate', objects=['MOCK_OBJECT'])
    track = tool('track', fps=3)
    answer = '<think>MOCK answer</think><answer>{"report":"MOCK ONLY","answer":0,"confidence":0.5}</answer>'
    sequences = [[segment,narrate,track,answer], [narrate,segment,track,answer],
                 [segment,segment,track,answer], [answer], [track,segment,track,answer],
                 ['MOCK invalid action',segment,narrate,track,answer]]
    interrupted = []
    counts = Counter()
    class MockPolicy:
        def __init__(self, *args):
            counts['policy_initializations'] += 1
        def __call__(self, row):
            if row['question_id'] == rows[a.num_shards]['question_id'] and not interrupted:
                interrupted.append(row['question_id'])
                raise runner.RunInterrupted('MOCK scheduler interruption')
            for _, observation in row['history']:
                assert observation.startswith('<information>') and observation.endswith('</information>')
                json.loads(observation[len('<information>'):-len('</information>')])
            counts['generations'] += 1
            return sequences[assignments[row['question_id']]][len(row['history'])]
    real_process = tool_backend.run_process
    def mocked_process(command, **kwargs):
        assert command[1:3] == ['-m', 'gu_sft.tool_worker']
        request = json.loads(Path(command[command.index('--request')+1]).read_text())
        counts['tool_' + request['tool']] += 1
        replacement = [sys.executable, '-m', 'scripts.mock_tool_worker'] + command[3:]
        real_process(replacement, **kwargs)
    real_rollout = runner.rollout
    def marked_rollout(*args, **kwargs):
        result = real_rollout(*args, **kwargs)
        result['simulation_only'] = True
        return result
    args = ['mock', '--test-dir', a.test_dir, '--model', a.model, '--tools-config', a.tools_config,
            '--tool-gpu', 'MOCK-TOOLS', '--num-shards', str(a.num_shards), '--max-turns', str(a.max_turns),
            '--max-new-tokens', str(a.max_new_tokens), '--question-timeout-seconds', str(a.question_timeout_seconds)]
    with (out/'workflow.log').open('x') as log, redirect_stdout(log), \
         patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES':'MOCK-POLICY,MOCK-TOOLS'}), \
         patch.object(tool_backend, 'check_config', return_value=check), \
         patch.object(runner, 'tools_identity', return_value=real_signature['tools']), \
         patch.object(runner, 'Policy', MockPolicy), \
         patch.object(runner, 'rollout', marked_rollout), \
         patch.object(tool_backend, 'run_process', mocked_process):
        for i in range(a.num_shards):
            argv = args + ['--shard-index',str(i),'--output-dir',str(out/f'shard-{i}')]
            with patch.object(sys, 'argv', argv):
                runner.main()
            if i == 0:
                assert not json.loads((out/'shard-0/progress.json').read_text())['complete']
            with patch.object(sys, 'argv', argv + ['--resume']):
                runner.main()
            assert json.loads((out/f'shard-{i}/progress.json').read_text())['complete']
            before = dict(counts)
            with patch.object(sys, 'argv', argv + ['--resume']):
                runner.main()
            assert dict(counts) == before, 'Completed resume unexpectedly repeated inference'
    assert len(interrupted) == 1
    try:
        merge(out, a.test_dir)
    except ValueError as exc:
        assert 'Simulated' in str(exc)
    else:
        raise AssertionError('Normal merge accepted mocked records')
    predictions = [json.loads(x) for x in merge(out, a.test_dir, allow_simulation=True).read_text().splitlines()]
    assert len(predictions) == len(rows) and all(r['valid'] for r in predictions)
    gold, prompts = load_subset(a.test_dir)
    try:
        score(gold, prompts, predictions)
    except ValueError as exc:
        assert 'Simulated' in str(exc)
    else:
        raise AssertionError('Normal scorer accepted mocked predictions')
    scored = score(gold, prompts, predictions, allow_simulation=True)
    assert scored['metrics']['overall']['total'] == len(rows)
    assert scored['metrics']['overall']['missing'] == 0
    report = dict(passed=True, simulation_only=True, gpu_execution_verified=False,
                  scope='local orchestration test; no model inference or tool computation',
                  questions=len(rows), shards=a.num_shards, signature=real_signature,
                  budgets=dict(max_turns=a.max_turns,max_new_tokens=a.max_new_tokens,
                               question_timeout_seconds=a.question_timeout_seconds),
                  mock_calls=dict(counts), scheduler_interruption_and_resume_verified=True,
                  completed_resume_does_not_repeat_work=True, real_scoring_rejects_mock_records=True,
                  injected_tool_errors=sum('tool_error' in e for r in predictions for e in r['trace']),
                  injected_format_errors=sum('format_error' in e for r in predictions for e in r['trace']),
                  scoring_denominators={k:v['total'] for k,v in scored['metrics'].items()})
    repo = Path(__file__).resolve().parents[1]
    report['validation_code_sha256'] = {name:runner.sha256(repo/name) for name in (
        'scripts/mock_sft_evaluation.py', 'scripts/mock_tool_worker.py',
        'gu_sft/merge_rollouts.py', 'gu_sft/evaluate_test.py')}
    runner.atomic_json(out/'report.json', report)
    print(json.dumps({k:v for k,v in report.items() if k!='signature'},indent=2))


if __name__ == '__main__':
    main()
