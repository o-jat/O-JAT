#!/usr/bin/env python3
# Authorized RL-only503-question queue; persistent servers and resumable2B training.
if __name__ == '__main__':
    import os as _q42_os, sys as _q42_sys
    _q42_job = _q42_os.environ.get('SLURM_ARRAY_JOB_ID') or _q42_os.environ.get('SLURM_JOB_ID')
    if _q42_job in ('23731409',):
        _q42_check = ['--check-only'] if '--check-only' in _q42_sys.argv else []
        _q42_os.execv(_q42_sys.executable, [_q42_sys.executable, '/work/nvme/bgiv/ziyir2/handy-run/rl-4b2b-queue-20261116/allocation_supervisor.py', '--job', _q42_job] + _q42_check)

#!/usr/bin/env python3
# Single-answer stage batches for the existing queued jobs below.
if __name__ == '__main__':
    import os as _segment0_os
    import sys as _segment0_sys
    _segment0_job = _segment0_os.environ.get('SLURM_ARRAY_JOB_ID') or _segment0_os.environ.get('SLURM_JOB_ID')
    if _segment0_job in ('23731409',):
        _segment0_os.execv(_segment0_sys.executable, [_segment0_sys.executable, '/work/nvme/bgiv/ziyir2/handy-run/single-answer-segment0-20261113/run.py', '--job', _segment0_job])

"""Run the requested native O-VAD evaluation on two GPUs without Slurm."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'config/evaluation.json')
    p.add_argument('--root', type=Path, required=True, help='New output, or the same output to continue')
    p.add_argument('--vlm-gpu', default='0')
    p.add_argument('--tracking-gpu', default='1')
    p.add_argument('--shards', help='Optional comma-separated shard numbers; default is all 109')
    args = p.parse_args()
    if args.vlm_gpu == args.tracking_gpu:
        p.error('Use separate VLM and tracking GPUs')
    run = args.root.resolve()
    code_root = ROOT / 'code'
    env = dict(os.environ, PYTHONPATH=str(code_root), PYTHONNOUSERSITE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for key in ('OVAD_CAMPAIGN', 'OVAD_ROUTE', 'OVAD_PILOT', 'OVAD_AUTO_SUBMIT'):
        env.pop(key, None)
    def call(*command, environ=env):
        subprocess.run([sys.executable, *map(str, command)], cwd=code_root, env=environ, check=True)
    if not (run/'plan.json').exists():
        call('-m', 'gu_sft.ovad_blind', 'prepare', '--config', args.config.resolve(), '--root', run)
    plan = json.loads((run/'plan.json').read_text())
    shards = list(range(len(plan['shards']))) if args.shards is None else [int(x) for x in args.shards.split(',')]
    if not shards or any(x < 0 or x >= len(plan['shards']) for x in shards):
        p.error('Shard index outside the prepared plan')
    shards = [index for index in shards if plan['shards'][index]]
    if not shards:
        print('No remaining questions in the requested shards; no models loaded.', flush=True)
        return
    # Never inject instrumentation into a shard that started with legacy code.
    legacy = any((run / f'shards/{shard:03d}').exists()
                 and not (run / f'shards/{shard:03d}' / 'latency-instrumentation.json').exists()
                 for shard in shards)
    if not legacy:
        code_root = ROOT / 'code-latency'
        env['PYTHONPATH'] = str(code_root)
    with tempfile.TemporaryDirectory(prefix='ovad-server-') as tmp, (run/'server.log').open('a') as log:
        ready = Path(tmp)/'ready.json'
        server = subprocess.Popen([sys.executable, '-m', 'gu_sft.ovad_server', '--model', plan['model_path'],
                                   '--ready', str(ready)], cwd=code_root,
                                  env=dict(env, CUDA_VISIBLE_DEVICES=args.vlm_gpu),
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic()+1200
            while not ready.exists():
                if server.poll() is not None:
                    raise RuntimeError('VLM server failed; see '+str(run/'server.log'))
                if time.monotonic() > deadline:
                    raise TimeoutError('VLM server startup exceeded 20 minutes')
                time.sleep(1)
            endpoint = json.loads(ready.read_text())['endpoint']
            tracking_env = dict(env, CUDA_VISIBLE_DEVICES=args.tracking_gpu, OVAD_TRACKING_GPU=args.tracking_gpu)
            for shard in shards:
                call('-m', 'gu_sft.ovad_blind', 'run', '--root', run, '--endpoint', endpoint,
                     '--shard', shard, environ=tracking_env)
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


if __name__ == '__main__':
    main()
