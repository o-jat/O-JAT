# Authorized RL-only503-question queue; persistent servers and resumable2B training.
if __name__ == '__main__':
    import os as _q42_os, sys as _q42_sys
    _q42_job = _q42_os.environ.get('SLURM_ARRAY_JOB_ID') or _q42_os.environ.get('SLURM_JOB_ID')
    if _q42_job in ('23847581', '23847582', '23847583', '23847585', '23847586'):
        _q42_check = ['--check-only'] if '--check-only' in _q42_sys.argv else []
        _q42_os.execv(_q42_sys.executable, [_q42_sys.executable, '/work/nvme/bgiv/ziyir2/handy-run/rl-4b2b-queue-20261116/allocation_supervisor.py', '--job', _q42_job] + _q42_check)

# User-authorized 4B/2B queue reassignment; other jobs retain their existing routes.
if __name__ == '__main__':
    import os as _q42_os, sys as _q42_sys
    _q42_job = _q42_os.environ.get('SLURM_ARRAY_JOB_ID') or _q42_os.environ.get('SLURM_JOB_ID')
    if _q42_job in ('23847581', '23847582', '23847583', '23847585', '23847586'):
        _q42_check = ['--check-only'] if '--check-only' in _q42_sys.argv else []
        _q42_os.execv(_q42_sys.executable, [_q42_sys.executable, '/work/nvme/bgiv/ziyir2/handy-run/pending-4b2b-20261116/dispatch.py', '--job', _q42_job] + _q42_check)

# Single-answer stage batches for the existing queued jobs below.
if __name__ == '__main__':
    import os as _segment0_os
    import sys as _segment0_sys
    _segment0_job = _segment0_os.environ.get('SLURM_ARRAY_JOB_ID') or _segment0_os.environ.get('SLURM_JOB_ID')
    if _segment0_job in ('23847581', '23847582', '23847583', '23847585', '23847586'):
        _segment0_os.execv(_segment0_sys.executable, [_segment0_sys.executable, '/work/nvme/bgiv/ziyir2/handy-run/single-answer-segment0-20261113/run.py', '--job', _segment0_job])

"""Run a bounded A40 backup with separate manifests and output directories."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

D = Path(__file__).resolve().parent
R = D.parent

def pending_ids(cfg, ids):
    if cfg.get('source_remaining_spec'):
        sys.path.insert(0, str(R/'nonarray-evaluation'))
        from remaining import Remaining
        remaining = Remaining(cfg['source_remaining_spec'])
        rows = {r['question_id']: r for r in remaining.spec['rows']}
        return [qid for qid in ids if remaining.own(rows[qid]) is None and remaining.external(rows[qid]) is None]
    # Reuse only the existing source's completed status; never import records
    # between model/device/code identities or write into its output tree.
    prompts = [json.loads(line) for line in (Path(cfg['test_dir'])/'test_prompts.jsonl').read_text().splitlines()]
    source = Path(cfg['source_output'])
    lookup = {row['question_id']: (i % 109, row) for i, row in enumerate(prompts)}
    pending = []
    for qid in ids:
        shard, row = lookup[qid]
        path = source/f'shard-{shard}'/'records'/f'{qid}.json'
        try:
            value = json.loads(path.read_text())
            manifest = json.loads((source/f'shard-{shard}'/'run.json').read_text())
            valid = (manifest['model']['path'] == cfg['model'] and qid in manifest['question_ids']
                     and value['question_id'] == qid and value['input'] == row['input']
                     and value['instruction'] == row['instruction'] and value.get('context') == 'tool_rollout'
                     and value.get('stop_reason') in {'final_answer','generation_error','turn_limit','question_timeout','tool_response_error','sample_error'})
        except (OSError, ValueError, KeyError, TypeError):
            valid = False
        if not valid:
            pending.append(qid)
    return pending

def select_policy_code(manifest):
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    batched = saved is not None and saved.get('scheduler') == 'track_stage_batches_v2'
    if batched or (saved is None and os.environ.get('SLURM_ARRAY_JOB_ID')):
        return R / 'stage-batched-evaluation-20261113' / 'a40-policy'
    return D/'policy'

def policy(label, task, gpus, smoke=False):
    cfg = json.loads((D/f'config/{label}.json').read_text())
    out = D/'results'/label/f'batch-{task:03d}'
    ids = cfg['batches'][task]
    if smoke:
        ids = ids[:1]
        out = D/'validation'/'sample'
    manifest = out/'run.json'
    selected_path = out.parent/(out.name+'-questions.json')
    if not manifest.exists():
        ids = ids if smoke else pending_ids(cfg, ids)
        if not ids:
            print('Already completed by the original campaign; no model loaded.', flush=True)
            return
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        selected_path.write_text(json.dumps(ids)+'\n')
    command = [str(R/'ovad-evaluation/.venv-policy/bin/python'), '-m', 'gu_sft.rollout',
        '--test-dir', cfg['test_dir'], '--model', cfg['model'], '--tools-config', cfg['tools_config'],
        '--output-dir', str(out), '--policy-device', 'cuda:0', '--tool-gpu', ','.join(gpus[2:]),
        '--num-shards', '1', '--shard-index', '0', '--max-turns', str(cfg['max_turns']),
        '--max-new-tokens', str(cfg['max_new_tokens']), '--question-timeout-seconds', str(cfg['question_timeout_seconds']),
        '--max-wall-seconds', '0', '--skip-preflight', '--question-ids', str(selected_path)]
    if cfg.get('run_config'):
        command += ['--run-config', cfg['run_config']]
    if manifest.exists():
        command += ['--resume']
    code_root = select_policy_code(manifest)
    env = dict(os.environ, PYTHONPATH=str(code_root), CUDA_VISIBLE_DEVICES=','.join(gpus),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', RESPONSE_ERROR_POLICY='continue', VALIDATION_MODE='direct')
    subprocess.run(command, cwd=code_root, env=env, check=True)
    if smoke:
        records = [json.loads(p.read_text()) for p in (out/'records').glob('*.json')]
        if len(records) != 1 or records[0]['stop_reason'] not in ('final_answer', 'turn_limit'):
            raise RuntimeError('Validation sample failed or timed out; production remains blocked')
        if any(turn.get('tool_error') for turn in records[0].get('trace', [])):
            raise RuntimeError('Tool error in validation; production remains blocked')

def ovad(task, gpus, smoke=False):
    cfg = json.loads((D/'config/ovad.json').read_text())
    root = Path(cfg['output'])
    plan = json.loads((root/'plan.json').read_text())
    if smoke:
        root = D/'validation/ovad'
        root.mkdir(parents=True, exist_ok=True)
        plan = dict(plan, root=str(root), shards=[[plan['shards'][task][0]]])
        (root/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
        task = 0
    elif not pending_ids(cfg, plan['shards'][task]):
        print('Already completed by the original campaign; no models loaded.', flush=True)
        return
    env = dict(os.environ, PYTHONPATH=str(D/'ovad'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    python = str(R/'ovad-evaluation/.venv-policy/bin/python')
    with tempfile.TemporaryDirectory(prefix='a40-ovad-') as tmp, (root/f'server-{task:03d}.log').open('a') as log:
        ready = Path(tmp)/'ready.json'
        server = subprocess.Popen([python, '-m', 'gu_sft.ovad_server', '--model', plan['model_path'], '--ready', str(ready)],
            env=dict(env, CUDA_VISIBLE_DEVICES=','.join(gpus[:2])), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic()+1200
            while not ready.exists():
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('OVAD server startup failed')
                time.sleep(1)
            endpoint = json.loads(ready.read_text())['endpoint']
            subprocess.run([python, '-m', 'gu_sft.ovad_blind', 'run', '--root', str(root), '--endpoint', endpoint,
                '--shard', str(task)], env=dict(env, CUDA_VISIBLE_DEVICES=gpus[2], OVAD_TRACKING_GPU=gpus[2]), check=True)
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
    if smoke:
        records = [json.loads(p.read_text()) for p in (root/'shards/000/records').glob('*.json')]
        if len(records) != 1 or records[0].get('status') not in ('answered', 'abstained'):
            raise RuntimeError('OVAD validation failed; production remains blocked')
        (D/'validation/ovad-passed.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID']))+'\n')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    gpus = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    expected = 3 if a.label == 'ovad' else 4
    if len(gpus) != expected or len(set(gpus)) != expected:
        raise RuntimeError(f'Expected exactly {expected} distinct allocated GPUs')
    if a.label == 'ovad':
        ovad(a.task, gpus, a.smoke)
    else:
        policy(a.label, a.task, gpus, a.smoke)
