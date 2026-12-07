#!/usr/bin/env python3
# Authorized RL-only503-question queue; persistent servers and resumable2B training.
if __name__ == '__main__':
    import os as _q42_os, sys as _q42_sys
    _q42_job = _q42_os.environ.get('SLURM_ARRAY_JOB_ID') or _q42_os.environ.get('SLURM_JOB_ID')
    if _q42_job in ('23812663',):
        _q42_check = ['--check-only'] if '--check-only' in _q42_sys.argv else []
        _q42_os.execv(_q42_sys.executable, [_q42_sys.executable, '/work/nvme/bgiv/ziyir2/handy-run/rl-4b2b-queue-20261116/allocation_supervisor.py', '--job', _q42_job] + _q42_check)

#!/usr/bin/env python3
# Single-answer stage batches for the existing queued jobs below.
if __name__ == '__main__':
    import os as _segment0_os
    import sys as _segment0_sys
    _segment0_job = _segment0_os.environ.get('SLURM_ARRAY_JOB_ID') or _segment0_os.environ.get('SLURM_JOB_ID')
    if _segment0_job in ('23812663',):
        _segment0_os.execv(_segment0_sys.executable, [_segment0_sys.executable, '/work/nvme/bgiv/ziyir2/handy-run/single-answer-segment0-20261113/run.py', '--job', _segment0_job])

"""Run real SFT/RL evaluation samples, without Slurm or smoke/preflight jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def select_code_root(manifest):
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    batched = (saved is not None and saved.get('scheduler') == 'track_stage_batches_v2')
    new_array_shard = saved is None and bool(os.environ.get('SLURM_ARRAY_JOB_ID'))
    if batched or new_array_shard:
        return ROOT.parent / 'stage-batched-evaluation-20261113' / 'h200-original'
    instrumented = saved is None or 'latency.py' in saved.get('code_sha256', {})
    return ROOT / ('code-latency' if instrumented else 'code')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'config/evaluation.json')
    p.add_argument('--policy-gpu', default='0')
    p.add_argument('--tool-gpu', default='1')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.policy_gpu == args.tool_gpu:
        p.error('Policy and tools must use separate GPUs')
    cfg = json.loads(args.config.read_text())
    selection = None
    if cfg.get('shard_plan'):
        plan_path = Path(cfg['shard_plan'])
        if hashlib.sha256(plan_path.read_bytes()).hexdigest() != cfg['shard_plan_sha256']:
            p.error('Remaining-question plan checksum changed')
        plan = json.loads(plan_path.read_text())
        if args.num_shards != plan['num_shards'] or not 0 <= args.shard_index < args.num_shards:
            p.error('Shard selection differs from the remaining-question plan')
        prompts = Path(cfg['test_dir']) / 'test_prompts.jsonl'
        if hashlib.sha256(prompts.read_bytes()).hexdigest() != plan['prompts_sha256']:
            p.error('Evaluation prompts differ from the remaining-question plan')
        selection = plan['shards'].get(str(args.shard_index))
        if selection is None:
            print(f'Shard {args.shard_index}: no remaining questions; no models loaded.', flush=True)
            return
        if hashlib.sha256(Path(selection['path']).read_bytes()).hexdigest() != selection['sha256']:
            p.error('Shard question-list checksum changed')
    # Existing shards retain their original code identity; only new shards (or
    # resumes already instrumented) use the isolated latency-logging package.
    manifest = Path(cfg['output']) / f'shard-{args.shard_index}' / 'run.json'
    code_root = select_code_root(manifest)
    env = dict(os.environ, PYTHONPATH=str(code_root), PYTHONNOUSERSITE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1',
               RESPONSE_ERROR_POLICY='continue', VALIDATION_MODE='direct',
               CUDA_VISIBLE_DEVICES=args.policy_gpu+','+args.tool_gpu)
    for key in ('RL_EVAL_CAMPAIGN','RL_EVAL_ROUTE'):
        env.pop(key, None)
    command = [sys.executable, '-m', 'gu_sft.rollout', '--test-dir', cfg['test_dir'],
               '--model', cfg['model'], '--tools-config', cfg['tools_config'],
               '--output-dir', str(Path(cfg['output'])/f'shard-{args.shard_index}'),
               '--policy-device', 'cuda:0', '--tool-gpu', args.tool_gpu,
               '--num-shards', str(args.num_shards), '--shard-index', str(args.shard_index),
               '--max-turns', str(cfg['max_turns']), '--max-new-tokens', str(cfg['max_new_tokens']),
               '--question-timeout-seconds', str(cfg['question_timeout_seconds']),
               '--max-wall-seconds', '0', '--skip-preflight']
    if selection is not None:
        # The plan already selected this original shard's unfinished questions.
        # Avoid re-sharding the filtered list; retain the original output folder.
        command[command.index('--num-shards') + 1] = '1'
        command[command.index('--shard-index') + 1] = '0'
        command.extend(['--question-ids', selection['path']])
    if cfg.get('run_config'):
        command.extend(['--run-config', cfg['run_config']])
    if args.resume:
        command.append('--resume')
    subprocess.run(command, cwd=code_root, env=env, check=True)


if __name__ == '__main__':
    main()
