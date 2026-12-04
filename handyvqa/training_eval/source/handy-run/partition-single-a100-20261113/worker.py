"""Run a bounded A40 backup with separate manifests and output directories."""
import argparse
from contextlib import contextmanager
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


@contextmanager
def process_context(env, cwd):
    """Run serial batches in one interpreter while preserving the launch environment."""
    previous_env, previous_path, previous_cwd = dict(os.environ), sys.path[:], Path.cwd()
    try:
        os.environ.clear()
        os.environ.update(env)
        sys.path.insert(0, str(cwd))
        os.chdir(cwd)
        yield
    finally:
        os.chdir(previous_cwd)
        sys.path[:] = previous_path
        os.environ.clear()
        os.environ.update(previous_env)


class AllocationRuntime:
    """Own the policy or OVAD server for the lifetime of one scheduled job."""
    def __init__(self):
        self.policy_cache = {}
        self.server = None
        self.server_key = None
        self.endpoint = None
        self.temporary = None
        self.log = None

    def ovad_endpoint(self, python, model, env, root):
        key = (python, model, env['PYTHONPATH'], env['CUDA_VISIBLE_DEVICES'])
        if self.server is not None:
            if key != self.server_key:
                raise ValueError('OVAD server model/environment changed between shards')
            if self.server.poll() is not None:
                raise RuntimeError('Persistent OVAD server exited; inspect server-persistent.log')
            print(json.dumps(dict(event='ovad_server_reused', model=model)), flush=True)
            return self.endpoint
        self.temporary = tempfile.TemporaryDirectory(prefix='a100-ovad-')
        ready = Path(self.temporary.name)/'ready.json'
        self.log = (root/'server-persistent.log').open('a')
        self.server_key = key
        try:
            self.server = subprocess.Popen([python, '-m', 'gu_sft.ovad_server', '--model', model,
                '--ready', str(ready)], env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic()+1200
            while not ready.exists():
                if self.server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('OVAD server startup failed; inspect server-persistent.log')
                time.sleep(1)
            self.endpoint = json.loads(ready.read_text())['endpoint']
            print(json.dumps(dict(event='ovad_server_loaded', model=model)), flush=True)
            return self.endpoint
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.server is not None:
            if self.server.poll() is None:
                try:
                    os.killpg(self.server.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(self.server.pid, signal.SIGKILL)
                    self.server.wait()
            self.server = None
        if self.log is not None:
            self.log.close()
            self.log = None
        if self.temporary is not None:
            self.temporary.cleanup()
            self.temporary = None
        self.policy_cache.clear()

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

def policy(label, task, gpus, smoke=False, runtime=None):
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
        '--output-dir', str(out), '--policy-device', 'cuda:0', '--tool-gpu', ','.join(gpus[int(os.environ['HANDY_POLICY_GPUS']):]),
        '--num-shards', '1', '--shard-index', '0', '--max-turns', str(cfg['max_turns']),
        '--max-new-tokens', str(cfg['max_new_tokens']), '--question-timeout-seconds', str(cfg['question_timeout_seconds']),
        '--max-wall-seconds', '0', '--skip-preflight', '--question-ids', str(selected_path)]
    if cfg.get('run_config'):
        command += ['--run-config', cfg['run_config']]
    if manifest.exists():
        command += ['--resume']
    env = dict(os.environ, PYTHONPATH=str(D/'policy'), CUDA_VISIBLE_DEVICES=','.join(gpus),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', RESPONSE_ERROR_POLICY='continue', VALIDATION_MODE='direct')
    if runtime is None:
        subprocess.run(command, cwd=D/'policy', env=env, check=True)
    else:
        with process_context(env, D/'policy'):
            from gu_sft.rollout import main
            main(command[3:], policy_cache=runtime.policy_cache)
    if smoke:
        records = [json.loads(p.read_text()) for p in (out/'records').glob('*.json')]
        if len(records) != 1 or records[0]['stop_reason'] not in ('final_answer', 'turn_limit'):
            raise RuntimeError('Validation sample failed or timed out; production remains blocked')
        if any(turn.get('tool_error') for turn in records[0].get('trace', [])):
            raise RuntimeError('Tool error in validation; production remains blocked')

def ovad(task, gpus, smoke=False, runtime=None):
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
    active = runtime if runtime is not None else AllocationRuntime()
    try:
        endpoint = active.ovad_endpoint(python, plan['model_path'],
            dict(env, CUDA_VISIBLE_DEVICES=','.join(gpus[:3])), root)
        subprocess.run([python, '-m', 'gu_sft.ovad_blind', 'run', '--root', str(root), '--endpoint', endpoint,
            '--shard', str(task)], env=dict(env, CUDA_VISIBLE_DEVICES=gpus[3], OVAD_TRACKING_GPU=gpus[3]), check=True)
    finally:
        if runtime is None:
            active.close()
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
    expected = 6 if a.label == '32b-original' else 4
    os.environ['HANDY_POLICY_GPUS'] = '3' if a.label == '32b-original' else '1'
    if len(gpus) != expected or len(set(gpus)) != expected:
        raise RuntimeError(f'Expected exactly {expected} distinct allocated GPUs')
    if a.label == 'ovad':
        ovad(a.task, gpus, a.smoke)
    else:
        policy(a.label, a.task, gpus, a.smoke)
