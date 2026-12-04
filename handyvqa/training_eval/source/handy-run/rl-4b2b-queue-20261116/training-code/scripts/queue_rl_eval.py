"""Prequeue RL evaluation; capture live source/config once training is complete."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

from gu_sft.rollout import atomic_json, load_test_prompts
from scripts.rl_chunk_state import MARKER, chunk_mode


CONFIG_KEYS = (
    'MODEL_PATH', 'TOOLS_CONFIG', 'TEST_DIR', 'DOMAIN_SPLIT_DIR', 'EVAL_ROOT',
    'NUM_SHARDS', 'CONCURRENCY', 'MAX_TURNS', 'MAX_NEW_TOKENS',
    'QUESTION_TIMEOUT_SECONDS', 'MAX_WALL_SECONDS', 'VALIDATION_MODE',
    'RESPONSE_ERROR_POLICY',
)
CHECKS = ('tests.test_queue_rl_eval', 'tests.test_eval_readiness_contracts',
          'tests.test_eval_response_failures', 'tests.test_eval_parse_step_continuation',
          'tests.test_eval_worker_boundaries', 'tests.test_rl_chunks',
          'tests.test_eval_sample_isolation', 'tests.test_rl_eval_queue_race')


def read_config(path):
    result = subprocess.run(['bash', '-c', 'set -e; set -a; source "$1"; env -0',
                             'read-eval-config', str(path)], check=True,
                            capture_output=True, env={'PATH': os.defpath})
    values = dict(item.split('=', 1) for item in result.stdout.decode().split('\0') if '=' in item)
    return {key: values[key] for key in CONFIG_KEYS if key in values}


def validate_config(config, plan):
    for key, expected in plan['pinned'].items():
        if config.get(key) != str(expected):
            raise ValueError(f'{key} differs from queued plan; update submission before release')
    for key in ('MAX_TURNS', 'MAX_NEW_TOKENS', 'QUESTION_TIMEOUT_SECONDS', 'MAX_WALL_SECONDS'):
        if int(config[key]) < 1:
            raise ValueError(f'{key} must be positive')
    if int(config['MAX_WALL_SECONDS']) > 11700:
        raise ValueError('Evaluation wall budget exceeds the submitted 3h30m allocation')
    if int(config['MAX_WALL_SECONDS']) < int(config['QUESTION_TIMEOUT_SECONDS']):
        raise ValueError('Question timeout exceeds the evaluation wall budget')
    if config.get('VALIDATION_MODE') != 'direct':
        raise ValueError('This queued plan uses direct SFT evaluation without a smoke test')
    if config.get('RESPONSE_ERROR_POLICY') not in ('continue', 'stop'):
        raise ValueError('Unknown response error policy')
    count = len(load_test_prompts(config['TEST_DIR']))
    if count != plan['questions'] or not 0 < int(config['CONCURRENCY']) <= int(config['NUM_SHARDS']) < count:
        raise ValueError('Question count or shard configuration differs from queued plan')


def prepare(plan_path):
    plan_path = Path(plan_path).resolve()
    control = plan_path.parent
    plan = json.loads(plan_path.read_text())
    if (control / 'ready.json').exists():
        raise ValueError('Snapshot already published; refusing to replace a shared evaluation version')
    # afterany is necessary for the racing allocations and cancelled unused tails.
    # Scheduler exit status alone never establishes scientific completion.
    if chunk_mode(plan['training_run']) != 'done':
        raise ValueError('RL has not published a verified final export and completion marker')
    config = read_config(plan['config'])
    validate_config(config, plan)
    output = Path(config['EVAL_ROOT'])
    if output.exists() and any(output.iterdir()):
        raise ValueError('Evaluation output is nonempty; refusing to mix runs')
    source = control / 'source'
    source.mkdir()  # An interrupted capture is retained for review, never reused.
    live = Path(plan['live_repo'])
    ignore = shutil.ignore_patterns('.git', '__pycache__', '*.pyc', '.pytest_cache')
    for name in ('gu_sft', 'scripts', 'configs', 'tests'):
        shutil.copytree(live / name, source / name, ignore=ignore)
    tools = json.loads(Path(config['TOOLS_CONFIG']).read_text())
    shutil.copytree(tools['repo'], source / 'TubeletGraph',
                    ignore=shutil.ignore_patterns('.git', '__pycache__', '*.pyc', 'thirdparty',
                                                  'output', '_interm_out', '_pred_out', '_vis_out', '_quant_out'))
    shutil.copyfile(tools['graph_config'], source / 'graph-config.yaml')
    tools['repo'] = str(source / 'TubeletGraph')
    tools['graph_config'] = str(source / 'graph-config.yaml')
    # CV dependencies and model weights are shared installations, not working-tree code.
    tools.setdefault('thirdparty_root', str(Path(plan['live_repo']) / 'TubeletGraph/thirdparty'))
    atomic_json(source / 'tools.json', tools)
    shutil.copyfile(plan['config'], source / 'submitted-config.env')
    config['TOOLS_CONFIG'] = str(source / 'tools.json')
    (source / 'evaluation.env').write_text(''.join(f'{key}={shlex.quote(value)}\n' for key, value in config.items()))
    campaign_path = control / 'campaign.json'
    if campaign_path.exists():
        campaign = json.loads(campaign_path.read_text())
        for route, settings in campaign['routes'].items():
            route_root = Path(settings['root'])
            if route_root.exists() and any(route_root.iterdir()):
                raise ValueError('Route output is nonempty; refusing to mix evaluation campaigns')
            directory = control / 'routes' / route
            directory.mkdir(parents=True, exist_ok=True)
            values = dict(config, EVAL_ROOT=str(route_root))
            (directory / 'evaluation.env').write_text(''.join(
                f'{key}={shlex.quote(value)}\n' for key, value in values.items()))
    # The existing SFT runner performs its normal hardware/model/tool checks.
    # Capturing source here adds no smoke inference or separate allocation.
    inventory = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(source.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    atomic_json(control / 'source-sha256.json', inventory)
    atomic_json(control / 'ready.json', dict(source=str(source), config=config,
                training_run=plan['training_run'], snapshot_job=os.environ.get('SLURM_JOB_ID'),
                source_manifest=str(control / 'source-sha256.json')))
    print('Published evaluation snapshot: ' + str(source), flush=True)


def start(plan_path):
    """Let the first array task capture source; all others reuse that snapshot."""
    plan_path = Path(plan_path).resolve()
    control = plan_path.parent
    plan = json.loads(plan_path.read_text())
    if (plan.get('scheduling_mode') == 'compete_now' and not (control / 'ready.json').exists()
            and not (Path(plan['training_run']) / MARKER).is_file()):
        requeue_until_model_ready(control)
    with (control / 'snapshot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (control / 'startup-failed.json').exists():
            raise ValueError('Evaluation startup previously failed; inspect startup-failed.json')
        if not (control / 'ready.json').exists():
            try:
                prepare(plan_path)
            except Exception as exc:
                atomic_json(control / 'startup-failed.json', dict(error=str(exc),
                            job_id=os.environ.get('SLURM_JOB_ID')))
                raise


def requeue_until_model_ready(control):
    """Return an early allocation to Slurm without failing/cancelling its array."""
    control = Path(control)
    master = os.environ.get('SLURM_ARRAY_JOB_ID', '')
    index = os.environ.get('SLURM_ARRAY_TASK_ID', '')
    campaign = json.loads((control / 'campaign.json').read_text())
    registered = [job for route in campaign['routes'].values() for job in route['jobs']]
    if master not in registered or not index.isdigit() or not 0 <= int(index) < campaign['num_shards']:
        raise ValueError('Refusing to requeue an unregistered evaluation task')
    task = master + '_' + index
    directory = control / 'model-not-ready'
    directory.mkdir(exist_ok=True)
    atomic_json(directory / (task + '.json'), dict(task=task, status='requeue_requested',
                reason='RL completion marker is not available; inference has not started',
                requested_at=time.time(), restart_count=os.environ.get('SLURM_RESTART_COUNT', '0')))
    print('RL model is not ready; returning allocation and requeueing task ' + task, flush=True)
    subprocess.run(['scontrol', 'requeue', task], check=True, capture_output=True, text=True, timeout=30)
    # Slurm terminates this batch process during requeue. Never return to the
    # submitted wrapper: its normal failure branch would cancel the whole array.
    while True:
        time.sleep(1)


def compete(plan_path):
    """Make the existing evaluation arrays eligible now, preserving their IDs."""
    plan_path = Path(plan_path).resolve()
    control = plan_path.parent
    plan = json.loads(plan_path.read_text())
    campaign = json.loads((control / 'campaign.json').read_text())
    jobs = [job for route in campaign['routes'].values() for job in route['jobs']]
    if not jobs or len(jobs) != len(set(jobs)) or any(not job.isdigit() for job in jobs):
        raise ValueError('Invalid evaluation campaign job list')
    before = {}
    for job in jobs:
        result = subprocess.run(['scontrol', 'show', 'job', job, '-o'], check=True,
                                capture_output=True, text=True, timeout=30)
        if 'JobState=PENDING' not in result.stdout:
            raise ValueError('Evaluation must still be pending to enable early GPU competition: ' + job)
        before[job] = result.stdout
    # Publish the early-allocation guard before removing any dependency. The
    # already-spooled batch script calls this live start() helper at allocation.
    plan['scheduling_mode'] = 'compete_now'
    plan['early_allocation_policy'] = 'requeue_until_model_ready'
    atomic_json(plan_path, plan)
    record = dict(status='enabling', previous_jobs=before, enabled_jobs=[], enabled_at=time.time())
    atomic_json(control / 'competition.json', record)
    try:
        for job in jobs:
            subprocess.run(['scontrol', 'update', 'JobId=' + job, 'Dependency='], check=True,
                           capture_output=True, text=True, timeout=30)
            record['enabled_jobs'].append(job)
            atomic_json(control / 'competition.json', record)
    except Exception:
        record['status'] = 'partially_enabled_inspect_before_retry'
        atomic_json(control / 'competition.json', record)
        raise
    record['status'] = 'eligible_without_training_dependency'
    atomic_json(control / 'competition.json', record)
    print(json.dumps(dict(jobs=jobs, status=record['status'],
                         early_allocation_policy=plan['early_allocation_policy']), indent=2))


def submit(config_path, training_run, control):
    live = Path(__file__).resolve().parents[1]
    config_path = Path(config_path).resolve()
    training_run = Path(training_run).resolve()
    control = Path(control).resolve()
    config = read_config(config_path)
    registry = json.loads(training_run.with_name(training_run.name + '.queue-race.json').read_text())
    if registry.get('version') != 1 or Path(registry['output_dir']).resolve() != training_run:
        raise ValueError('Invalid RL queue registry')
    jobs = [job for route in registry['routes'].values() for job in route]
    if not jobs or any(not re.fullmatch(r'\d+', job) for job in jobs) or len(set(jobs)) != len(jobs):
        raise ValueError('Invalid or duplicate training allocation IDs')
    python = '/scratch/ziyir2/GU_SFT/venvs/sft/bin/python'
    plan = dict(version=1, live_repo=str(live), config=str(config_path), training_run=str(training_run),
                training_jobs=jobs, python=python, questions=len(load_test_prompts(config['TEST_DIR'])),
                pinned={key: config[key] for key in ('MODEL_PATH', 'EVAL_ROOT', 'NUM_SHARDS', 'CONCURRENCY')})
    if Path(config['MODEL_PATH']).resolve() != training_run / 'final':
        raise ValueError('Evaluation model must be the selected RL run final export')
    validate_config(config, plan)
    control.mkdir(parents=True, exist_ok=False)
    atomic_json(control / 'plan.json', plan)
    record = dict(status='submitting', jobs={}, commands=[])
    atomic_json(control / 'submission.json', record)

    def queue(stage, dependency, *, gpu=False, array=False):
        command = ['sbatch', '--parsable', '--hold', '--account=ziyir2-ic', '--partition=secondary',
                   '--nodes=1', '--ntasks=1', '--job-name=rl008-eval-' + stage,
                   '--cpus-per-task=' + ('8' if gpu else '2'), '--mem=' + ('192G' if gpu else '16G'),
                   '--time=' + ('03:30:00' if gpu else '00:30:00'),
                   '--output=' + str(control / (stage + '-%A_%a.out')),
                   '--error=' + str(control / (stage + '-%A_%a.err')),
                   '--dependency=' + dependency, '--kill-on-invalid-dep=yes',
                   '--export=ALL,RL_EVAL_CONTROL=' + str(control) + ',RL_EVAL_STAGE=' + stage + ',RL_EVAL_LIVE_REPO=' + str(live)]
        if gpu:
            command += ['--gres=gpu:H100:2', '--constraint=H100', '--signal=TERM@120']
        if array:
            command += [f'--array=0-{int(config["NUM_SHARDS"])-1}%{config["CONCURRENCY"]}']
        command += [str(live / 'scripts/queued_rl_eval.slurm')]
        record['commands'].append(command)
        atomic_json(control / 'submission.json', record)
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        job = result.stdout.strip().split(';')[0]
        if not re.fullmatch(r'\d+', job):
            raise ValueError('Ambiguous sbatch response; inspect submission.json before retrying')
        record['jobs'][stage] = job
        atomic_json(control / 'submission.json', record)
        return job

    # Hold every stage until the entire chain has been recorded and verified.
    try:
        formal = queue('formal', 'afterany:' + ':'.join(jobs), gpu=True, array=True)
        queue('merge', 'afterok:' + formal)
        for job in record['jobs'].values():
            subprocess.run(['scontrol', 'show', 'job', job], check=True, capture_output=True, text=True)
        # Release downstream stages first; dependencies still prevent execution.
        for job in reversed(list(record['jobs'].values())):
            subprocess.run(['scontrol', 'release', job], check=True, capture_output=True, text=True)
    except Exception:
        record['status'] = 'incomplete_inspect_before_retry'
        atomic_json(control / 'submission.json', record)
        raise
    record['status'] = 'submitted'
    atomic_json(control / 'submission.json', record)
    print(json.dumps(record, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    queue = sub.add_parser('submit')
    queue.add_argument('--config', required=True)
    queue.add_argument('--training-run', required=True)
    queue.add_argument('--control', required=True)
    freeze = sub.add_parser('prepare')
    freeze.add_argument('plan')
    startup = sub.add_parser('start')
    startup.add_argument('plan')
    immediate = sub.add_parser('compete')
    immediate.add_argument('plan')
    args = parser.parse_args()
    if args.action == 'submit':
        submit(args.config, args.training_run, args.control)
    elif args.action == 'prepare':
        prepare(args.plan)
    elif args.action == 'start':
        start(args.plan)
    else:
        compete(args.plan)


if __name__ == '__main__':
    main()
