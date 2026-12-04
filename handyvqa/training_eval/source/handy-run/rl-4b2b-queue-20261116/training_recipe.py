#!/usr/bin/env python3
"""Run the original 4B GRPO recipe with a dedicated judge, without Slurm."""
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


def training_command(cfg, output, resume=False):
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
        '--nproc_per_node=2', '--max-restarts=0', '--monitor-interval=1',
        'training/rl.py', '--task', 'handyvqa', '--input', cfg['train_jsonl'],
        '--model_id', cfg['sft_model'], '--output_dir', str(output),
        '--frame_cache_dir', cfg['frame_cache'], '--deepspeed', cfg['deepspeed'],
        '--ddp_timeout', '300', '--max_samples', '938', '--sample_strategy', 'stratified',
        '--answer_frac', '0.8', '--epochs', '1', '--batch_size', '1', '--grad_accum', '32',
        '--num_generations', '8', '--steps_per_generation', '4', '--num_iterations', '1',
        '--loss_type', 'grpo', '--epsilon', '0.2', '--beta', '0.01',
        '--tool_alpha1', '0.4', '--tool_alpha2', '0.3', '--reward_design', 'paper_judge',
        '--judge_model', cfg['judge_model'], '--tool_sft_coef', '0', '--no-freeze_vision_encoder',
        '--log_completion_rewards', '--max_completion_length', '1024', '--learning_rate', '1e-6',
        '--warmup_ratio', '0.03', '--lr_scheduler_type', 'constant_with_warmup',
        '--optim', 'adamw_torch', '--save_steps', '10', '--logging_steps', '1', '--max_steps', '-1']
    if resume:
        command.append('--resume')
    return command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    if type(cfg.get('resume', False)) is not bool:
        p.error('Configuration resume must be a boolean')
    # Queued batch scripts read this destination configuration at launch.
    # Resume still goes through the trainer's strict manifest/checkpoint guards.
    args.resume = args.resume or cfg.get('resume', False)
    for key in ('sft_model', 'judge_model', 'train_jsonl', 'output_dir', 'frame_cache', 'judge_cache'):
        cfg[key] = str(Path(cfg[key]).expanduser().resolve())
    cfg['deepspeed'] = str(ROOT/'code/configs/deepspeed/zero2-cpu-optimizer.json')
    policy_gpus = [str(x) for x in cfg.get('policy_gpus', ['0','1'])]
    judge_gpu = str(cfg.get('judge_gpu', '2'))
    if len(policy_gpus) != 2 or len(set(policy_gpus+[judge_gpu])) != 3:
        p.error('The preserved recipe uses two policy GPUs and one separate judge GPU')
    output = Path(cfg['output_dir'])
    if not args.resume and output.exists() and any(output.iterdir()):
        p.error('Choose a fresh output directory; --resume requires a complete optimizer checkpoint')
    logs = output.parent/(output.name+'-launcher-logs')
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT/'code'), PYTHONNOUSERSITE='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
        GU_RL_EXPECTED_WORLD_SIZE='2', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    for key in ('RL_EVAL_CAMPAIGN','RL_EVAL_ROUTE','GU_RL_JUDGE_STATE_FILES',
                'RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT'):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix='rl-4b-judge-') as tmp, (logs/'judge.log').open('a') as log:
        ready = Path(tmp)/'ready.json'
        judge = subprocess.Popen([sys.executable, 'scripts/rl_judge_server.py',
            '--model', cfg['judge_model'], '--cache', cfg['judge_cache'],
            '--journal', str(logs/'judge-scores.jsonl'), '--state-file', str(ready)],
            cwd=ROOT/'code', env=dict(env, CUDA_VISIBLE_DEVICES=judge_gpu),
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic()+1200
            while not ready.exists():
                if judge.poll() is not None:
                    raise RuntimeError('Judge startup failed; see '+str(logs/'judge.log'))
                if time.monotonic() > deadline:
                    raise TimeoutError('Judge startup exceeded 20 minutes')
                time.sleep(1)
            env.update(CUDA_VISIBLE_DEVICES=','.join(policy_gpus), GU_RL_JUDGE_STATE_FILE=str(ready))
            with (logs/'training.log').open('a') as training_log:
                subprocess.run(training_command(cfg, output, args.resume), cwd=ROOT/'code', env=env,
                               stdout=training_log, stderr=subprocess.STDOUT, check=True)
        finally:
            if judge.poll() is None:
                os.killpg(judge.pid, signal.SIGTERM)
                try:
                    judge.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(judge.pid, signal.SIGKILL)
                    judge.wait()


if __name__ == '__main__':
    main()
