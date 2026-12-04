"""Production 2B SFT then GRPO; caller holds the shared training lock."""
import importlib.util
import os
from pathlib import Path
import subprocess
import time
from common import D, R, atomic, read, model_files, run_owned, start_owned, stop_owned, proc_identity

CODE = D / 'training-code'
PYTHON = str(R / 'rl-4b/.venv/bin/python')
CHECKPOINT_RESERVE_SECONDS = 600


def training_capacity(gpus, hardware=None):
    count = gpus if isinstance(gpus, int) else len(gpus)
    single_judge = str(hardware).lower() == 'h200'
    return dict(sft=count >= 2, rl=count >= (3 if single_judge else 4),
                policy_gpus=2, minimum_judge_gpus=1 if single_judge else 2)


def training_needed(gpus, deployment, hardware=None):
    capacity = training_capacity(gpus, hardware)
    if not (D / 'training/sft-ready.json').exists():
        return capacity['sft']
    return not (D / 'training/rl-ready.json').exists() and capacity['rl']


def checkpoint(output):
    spec = importlib.util.spec_from_file_location('checkpoints', CODE / 'gu_sft/rl_checkpoint.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.latest_complete_checkpoint(output)


def quarantine_partial_checkpoints(output):
    """Preserve interrupted saves outside the trainer's checkpoint namespace."""
    spec = importlib.util.spec_from_file_location('checkpoints', CODE / 'gu_sft/rl_checkpoint.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    moved = []
    for folder in output.glob('checkpoint-*'):
        if (folder.is_dir() and folder.name.removeprefix('checkpoint-').isdigit()
                and not module.is_complete_checkpoint(folder)):
            archive = output / 'incomplete-checkpoints'
            archive.mkdir(exist_ok=True)
            destination = archive / (folder.name + '-' + str(time.time_ns()))
            folder.rename(destination)
            moved.append(str(destination))
    return moved


def prepare_output(output, marker):
    if marker.exists():
        if read(marker)['files'] != model_files(output / 'final'):
            raise ValueError('Published model changed: ' + str(output))
        return 'complete'
    latest = checkpoint(output)
    if output.exists() and any(output.iterdir()) and latest is None:
        # Never erase a failed attempt that did not reach its first full save.
        output.rename(output.with_name(output.name + '.incomplete-' + str(time.time_ns())))
    elif latest is not None:
        quarantine_partial_checkpoints(output)
    return latest


def sft_command(deployment, output, resume):
    base = deployment.get('training_base_model', str(R / 'models/Qwen3-VL-2B-Instruct'))
    command = [PYTHON, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               '--nproc_per_node=2', '--max-restarts=0', '-m', 'gu_sft.train',
               '--train-data', deployment['training_data'], '--model', base,
               '--output-dir', str(output), '--deepspeed', str(CODE / 'configs/deepspeed/zero3-cpu-optimizer.json'),
               '--epochs', '1', '--batch-size', '1', '--grad-accum', '8', '--learning-rate', '5e-6',
               '--vision-preprocessing', 'vad', '--sample-interval', '10', '--max-image-size', '512',
               '--precision', 'bf16', '--attention', 'sdpa', '--save-steps', '20', '--logging-steps', '1',
               '--workers', '0', '--save-total-limit', '2']
    if resume:
        command += ['--resume-from-checkpoint', resume]
    return command


def slice_result(output):
    value = read(output / 'training-progress.json')
    if type(value.get('complete')) is not bool:
        raise ValueError('Training did not publish a typed completion result')
    if value['complete'] != (int(value['global_step']) >= int(value['max_steps']) > 0):
        raise ValueError('Training completion disagrees with optimizer progress')
    latest = checkpoint(output)
    if latest is None:
        raise ValueError('Training exited without a complete optimizer checkpoint')
    state = read(Path(latest) / 'trainer_state.json')
    if int(state['global_step']) != int(value['global_step']):
        raise ValueError('Published progress is ahead of the complete checkpoint')
    return dict(value, checkpoint=latest)


def training_environment(gpus, deadline):
    env = dict(os.environ, PYTHONPATH=str(CODE), PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', GU_RL_EXPECTED_WORLD_SIZE='2',
               HANDY_TRAIN_SOFT_DEADLINE_UNIX=str(time.time() + max(0, deadline-time.monotonic()-CHECKPOINT_RESERVE_SECONDS)))
    for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
                 'GU_RL_JUDGE_STATE_FILE', 'GU_RL_JUDGE_STATE_FILES', 'HANDY_PHASE_READY',
                 'HANDY_SPECIALIST_READY', 'HANDY_PREFLIGHT_LOCAL_LOAD'):
        env.pop(name, None)
    return env, dict(env, CUDA_VISIBLE_DEVICES=','.join(gpus[:2]))


def train(gpus, deadline, deployment, status, hardware=None):
    """Return phase disposition; a partial slice never publishes final readiness."""
    capacity = training_capacity(gpus, hardware)
    if not capacity['sft']:
        raise ValueError('SFT requires the preserved two-policy-GPU world size')
    (D / 'training').mkdir(parents=True, exist_ok=True)
    env, policy_env = training_environment(gpus, deadline)
    sft = D / 'training/sft'
    sft_marker = D / 'training/sft-ready.json'
    resume = prepare_output(sft, sft_marker)
    if resume != 'complete':
        command = sft_command(deployment, sft, resume)
        status('sft_training', checkpoint=resume, policy_gpus=gpus[:2], command=command)
        run_owned(command, env=policy_env, cwd=CODE, log=D / 'training/sft.log', deadline=deadline)
        progress = slice_result(sft)
        if not progress['complete']:
            status('sft_checkpointed', **progress)
            return dict(status='yielded', phase='sft', **progress)
        atomic(sft_marker, dict(files=model_files(sft / 'final'), job=os.environ['SLURM_JOB_ID'],
                               finished_unix=time.time(), training_data=deployment['training_data'],
                               progress=progress))
    rl = D / 'training/rl'
    marker = D / 'training/rl-ready.json'
    resume = prepare_output(rl, marker)
    if resume == 'complete':
        return dict(status='complete', phase='rl')
    if not capacity['rl']:
        status('sft_complete_rl_pending', reason='No separate BF16 judge capacity; two policy ranks preserved')
        return dict(status='waiting_for_rl_capacity', phase='rl')
    if deadline - time.monotonic() < 1800:
        status('sft_complete_rl_pending', reason='Not enough allocation time for judge load and training')
        return dict(status='yielded', phase='rl')
    spec = importlib.util.spec_from_file_location('recipe', D / 'training_recipe.py')
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    cfg = dict(sft_model=str(sft / 'final'), judge_model=str(R / 'models/Qwen3-VL-32B-Instruct'),
               train_jsonl=deployment['training_data'], frame_cache=str(D / 'cache/rl-frames'),
               deepspeed=str(CODE / 'configs/deepspeed/zero2-cpu-optimizer.json'))
    command = recipe.training_command(cfg, rl, bool(resume))
    command[0] = PYTHON
    ready = D / 'training' / f'judge-{os.environ["SLURM_JOB_ID"]}-{time.time_ns()}.json'
    judge_command = [PYTHON, str(CODE / 'scripts/rl_judge_server.py'), '--model', cfg['judge_model'],
                     '--cache', str(D / 'cache/rl-judge.sqlite3'), '--journal', str(D / 'training/judge-scores.jsonl'),
                     '--state-file', str(ready)]
    status('rl_judge_loading', policy_gpus=gpus[:2], judge_gpus=gpus[2:], checkpoint=resume,
           command=command, judge_command=judge_command)
    with (D / 'training/judge.log').open('a') as log:
        judge = start_owned(judge_command, cwd=CODE, env=dict(env, CUDA_VISIBLE_DEVICES=','.join(gpus[2:])),
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            limit = min(deadline-CHECKPOINT_RESERVE_SECONDS, time.monotonic()+1200)
            while not ready.exists():
                if judge.poll() is not None or time.monotonic() >= limit:
                    raise RuntimeError('Judge startup failed; see training/judge.log')
                time.sleep(2)
            if read(ready).get('pid') != judge.pid:
                raise RuntimeError('Judge readiness does not identify the launched process')
            status('rl_training', judge_identity=proc_identity(judge.pid), checkpoint=resume)
            run_owned(command, env=dict(policy_env, GU_RL_JUDGE_STATE_FILE=str(ready)), cwd=CODE,
                      log=D / 'training/rl.log', deadline=deadline)
            progress = slice_result(rl)
            if not progress['complete']:
                status('rl_checkpointed', **progress)
                return dict(status='yielded', phase='rl', **progress)
            atomic(marker, dict(files=model_files(rl / 'final'), job=os.environ['SLURM_JOB_ID'],
                                finished_unix=time.time(), source_sft=str(sft / 'final'), progress=progress))
            status('rl_complete')
            return dict(status='complete', phase='rl', **progress)
        finally:
            stop_owned(judge)
