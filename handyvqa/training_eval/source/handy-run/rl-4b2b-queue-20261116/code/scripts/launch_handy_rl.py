#!/usr/bin/env python3
"""Run HanDyVQA RL on four policy GPUs and two dedicated judge replicas."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
STORAGE = Path('/mnt/handy')
OUTPUT = Path(os.environ.get('OUTPUT_DIR', '/root/handy-runtime/runs/qwen3vl-8b-handyvqa-rl-008'))
DEFAULT_DEEPSPEED = 'configs/deepspeed/zero3-gpu-optimizer.json'
POLICY_GPUS = 4
JUDGE_GPUS = 2
WORKER = 'scripts/rl_pod_worker.py'
POLICY_MODEL = Path(os.environ.get('MODEL_PATH', str(STORAGE / 'models/qwen3vl-8b-handyvqa-sft')))
JUDGE_MODEL = Path(os.environ.get('JUDGE_MODEL', str(STORAGE / 'models/Qwen3-VL-32B-Instruct')))
FRAME_CACHE = Path(os.environ.get('RL_FRAME_CACHE', '/tmp/handy-runtime-cache/rl_frames'))


def training_command(output, resume=False, deepspeed=DEFAULT_DEEPSPEED):
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               f'--nproc_per_node={POLICY_GPUS}', '--max-restarts=0', '--monitor-interval=1',
               WORKER, '--task', 'handyvqa',
               '--input', str(STORAGE / 'data/train.jsonl'),
               '--model_id', str(POLICY_MODEL),
               '--output_dir', str(output), '--frame_cache_dir', str(FRAME_CACHE),
               '--deepspeed', str(deepspeed), '--ddp_timeout', '300',
               '--max_samples', '938', '--sample_strategy', 'stratified', '--answer_frac', '0.8',
               '--seed', '42', '--epochs', '1', '--batch_size', '1', '--grad_accum', '16',
               '--num_generations', '8', '--steps_per_generation', '2', '--num_iterations', '1',
               '--loss_type', 'grpo', '--epsilon', '0.2', '--beta', '0.01',
               '--tool_alpha1', '0.4', '--tool_alpha2', '0.3', '--reward_design', 'paper_judge',
               '--judge_model', str(JUDGE_MODEL),
               '--tool_sft_coef', '0', '--no-freeze_vision_encoder', '--log_completion_rewards',
               '--max_completion_length', '1024', '--learning_rate', '1e-6', '--warmup_ratio', '0.03',
               '--lr_scheduler_type', 'constant_with_warmup', '--optim', 'adamw_torch',
               '--save_steps', '5', '--logging_steps', '1', '--max_steps', '-1',
               '--push_to_hub', '--hf_repo', 'Joshkn/Handyvqa-Qwen-8B-RL']
    if resume:
        command.append('--resume')
    return command


def check_persistent_files():
    custom = json.loads((STORAGE / 'migration/custom-files-verified.json').read_text())
    judge = json.loads((STORAGE / 'migration/judge-download-status.json').read_text())
    if custom['phase'] != 'verified' or judge['phase'] != 'complete':
        raise RuntimeError('Migrated policy/data or judge checksums are not yet verified')
    for path in ['data/train.jsonl', 'models/qwen3vl-8b-handyvqa-sft/config.json',
                 'models/Qwen3-VL-32B-Instruct/model.safetensors.index.json']:
        if not (STORAGE / path).is_file():
            raise FileNotFoundError(STORAGE / path)
    if not Path(os.environ.get('HF_TOKEN_PATH', '')).is_file():
        raise RuntimeError('Hugging Face write credential missing; public repositories still require write authentication')


def memory_limit():
    limits = []
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemTotal:'):
            limits.append(int(line.split()[1]) * 1024)
    for name in ['/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes']:
        try:
            value = Path(name).read_text().strip()
            if value.isdigit():
                limits.append(int(value))
        except FileNotFoundError:
            pass
    return min(limits)


def check_hardware(indices):
    data = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.free,name',
                                    '--format=csv,noheader,nounits'], text=True)
    cards = {row[0].strip(): row for row in csv.reader(io.StringIO(data))}
    for index in indices:
        row = cards.get(index)
        if row is None or float(row[1]) < 78000 or float(row[2]) < 74000:
            raise RuntimeError(f'GPU {index} needs a free 80-GB-class card: {row}')
    ram = memory_limit() / 2**30
    if ram < 256:
        raise RuntimeError(f'Host RAM limit is {ram:.1f} GiB; allocate about 320 GiB (minimum guard 256 GiB)')
    # S3FS advertises an arbitrary size, so its statvfs is not a quota check.
    free = shutil.disk_usage('/root').free / 2**30
    if free < 200:
        raise RuntimeError(f'Native scratch has only {free:.1f} GiB free; need at least 200 GiB for loading/build/write caches')
    return dict(gpus=[cards[x] for x in indices], host_ram_gib=ram, native_free_gib=free)


def stop(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='CPU import/config checks; never load a model or start training')
    parser.add_argument('--resume', action='store_true', help='Resume only a complete checkpoint of this same run')
    parser.add_argument('--gpus', default='0,1,2,3,4,5', help='Four policy GPU indices followed by two judge indices')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--deepspeed', default=os.environ.get('DEEPSPEED_CONFIG', DEFAULT_DEEPSPEED),
                        help='DeepSpeed JSON; defaults to ZeRO-3 with GPU AdamW for 6 x H100')
    args = parser.parse_args()
    os.chdir(REPO)
    deepspeed_path = Path(args.deepspeed)
    deepspeed_config = json.loads(deepspeed_path.read_text())
    check_persistent_files()
    if args.prepare_only:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ['ACCELERATE_USE_CPU'] = 'true'
        from training.rl import get_parser, build_grpo_kwargs
        from gu_sft.rl_zero2 import install_zero2_offload_accumulation_fix
        from trl import GRPOConfig
        command = training_command(args.output_dir, args.resume, args.deepspeed)
        parsed = get_parser().parse_args(command[command.index(WORKER) + 1:])
        parsed.use_cpu = True
        parsed.deepspeed = None
        parsed.precision = 'fp32'
        parsed.freeze_vision_encoder = False
        kwargs = build_grpo_kwargs(parsed)
        # A single CPU process validates the same global microbatch size as
        # the four production ranks. This path never builds a model/trainer.
        kwargs['per_device_train_batch_size'] *= POLICY_GPUS
        config = GRPOConfig(**kwargs)
        install_zero2_offload_accumulation_fix(deepspeed_config)
        subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
        result = dict(status='passed', torch=__import__('torch').__version__,
                      policy_gpus=POLICY_GPUS, judge_gpus=JUDGE_GPUS, grad_accum=config.gradient_accumulation_steps,
                      steps_per_generation=parsed.steps_per_generation, training_started=False,
                      current_ram_gib=memory_limit()/2**30, recommended_ram_gib=320,
                      deepspeed_config=str(deepspeed_path), zero_stage=deepspeed_config['zero_optimization']['stage'],
                      optimizer_offload=deepspeed_config['zero_optimization'].get('offload_optimizer', {}).get('device', 'none'),
                      persistent_code=str(REPO), checkpoint_directory=str(args.output_dir))
        (STORAGE / 'migration/runtime-cpu-check.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)
        return
    indices = [x.strip() for x in args.gpus.split(',')]
    total_gpus = POLICY_GPUS + JUDGE_GPUS
    if len(indices) != total_gpus or len(set(indices)) != total_gpus or any(not x.isdigit() for x in indices):
        parser.error('--gpus requires six distinct numeric GPU indices')
    hardware = check_hardware(indices)
    from gu_sft.rl_publish import export_files
    if (args.output_dir / 'final').is_dir():
        export_files(args.output_dir / 'final')
        raise RuntimeError('Final export already exists. Check hf-upload.json or use scripts/publish_rl_final.py to retry publication')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if not args.resume:
            parser.error('Nonempty output directory: use --resume for the same run or choose --output-dir')
        from gu_sft.rl_checkpoint import latest_complete_checkpoint
        if latest_complete_checkpoint(args.output_dir) is None:
            parser.error('No complete resumable checkpoint found')
    elif args.resume:
        parser.error('--resume requested for an empty run')
    run_id = time.strftime('%Y%m%d-%H%M%S')
    logs = Path('/tmp/handy-training-logs') / ('rl-' + run_id)
    logs.mkdir(parents=True, exist_ok=True)
    (logs / 'hardware.json').write_text(json.dumps(hardware, indent=2) + '\n')
    native = Path('/root/handy-runtime/cache')
    native.mkdir(parents=True, exist_ok=True)
    scratch = Path('/tmp/handy-runtime-cache')
    scratch.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1', GU_RL_EXPECTED_WORLD_SIZE=str(POLICY_GPUS),
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', MAX_JOBS='4',
               HF_HOME=str(native / 'huggingface'), TORCH_HOME=str(native / 'torch'),
               TORCH_EXTENSIONS_DIR=str(scratch / ('extensions-' + os.uname().nodename)),
               TRITON_CACHE_DIR=str(scratch / 'triton'), TMPDIR=str(scratch / 'tmp'),
               NCCL_DEBUG='INFO', TORCH_NCCL_ASYNC_ERROR_HANDLING='3',
               TORCH_NCCL_ENABLE_MONITORING='1', TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC='120')
    Path(env['TMPDIR']).mkdir(exist_ok=True)
    Path(env['TRITON_CACHE_DIR']).mkdir(exist_ok=True)
    states = [native / f'judge-state-{run_id}-{index}.json' for index in range(JUDGE_GPUS)]
    env['GU_RL_JUDGE_STATE_FILES'] = json.dumps([str(state) for state in states])
    env['GU_RL_JUDGE_STATE_FILE'] = str(states[0])
    # SQLite locking needs native storage. Its journal of real reports is persistent.
    judges = []
    trainer = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        for index, state in enumerate(states):
            judge_env = dict(env, CUDA_VISIBLE_DEVICES=indices[POLICY_GPUS + index])
            with (logs / f'judge-{index}.log').open('ab', buffering=0) as log:
                judge = subprocess.Popen([sys.executable, 'scripts/rl_judge_server.py', '--model',
                    str(JUDGE_MODEL), '--cache', str(native / f'judge-cache-{index}.sqlite'),
                    '--journal', str(logs / f'judge-{index}-reports.jsonl'), '--state-file', str(state)],
                    env=judge_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                judges.append(judge)
        print(f'Loading two frozen 32B judge replicas; progress: {logs}/judge-0.log and judge-1.log', flush=True)
        while not all(state.is_file() for state in states):
            for index, judge in enumerate(judges):
                if judge.poll() is not None:
                    raise RuntimeError(f'Judge {index} startup failed; inspect {logs}/judge-{index}.log')
            time.sleep(2)
        # No synthetic report is scored at startup. Training supplies real final answers.
        policy_env = dict(env, CUDA_VISIBLE_DEVICES=','.join(indices[:POLICY_GPUS]))
        trainer = subprocess.Popen([sys.executable, 'scripts/rl_failfast.py', '--logs', str(logs), '--',
                                    *training_command(args.output_dir, args.resume, args.deepspeed)], env=policy_env)
        while trainer.poll() is None:
            for index, judge in enumerate(judges):
                if judge.poll() is not None:
                    raise RuntimeError(f'Dedicated judge {index} exited during training')
            time.sleep(2)
        if trainer.returncode:
            raise RuntimeError(f'Training exited with code {trainer.returncode}; inspect {logs}')
        export_files(args.output_dir / 'final')
        print(f'Training and final publication completed: {args.output_dir}', flush=True)
    finally:
        # The supervisor must get SIGTERM and clean up its torchrun descendants.
        if trainer is not None and trainer.poll() is None:
            trainer.terminate()
            try:
                trainer.wait(timeout=45)
            except subprocess.TimeoutExpired:
                trainer.kill()
                trainer.wait()
        for judge in judges:
            stop(judge)


if __name__ == '__main__':
    main()
