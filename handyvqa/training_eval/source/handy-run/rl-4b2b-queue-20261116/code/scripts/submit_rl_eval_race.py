"""Queue compatible H100/H200 evaluation routes and one normal CPU merger."""
import argparse
import json
from pathlib import Path
import subprocess

from gu_sft.rollout import atomic_json, load_test_prompts
from scripts.queue_rl_eval import read_config, validate_config


ROUTES = {
    'secondary_h100': dict(partition='secondary', gpu='H100', constraint='H100'),
    'scavenger_h100': dict(partition='scavenger', gpu='H100', constraint='H100'),
    'scavenger_h200': dict(partition='scavenger', gpu='H200', constraint='h200'),
    'illinois_h200': dict(partition='IllinoisComputes-GPU', gpu='H200', constraint='h200'),
}


def submit(config_path, training_run, control):
    live = Path(__file__).resolve().parents[1]
    control = Path(control).resolve()
    config_path = Path(config_path).resolve()
    training_run = Path(training_run).resolve()
    config = read_config(config_path)
    registry = json.loads(training_run.with_name(training_run.name + '.queue-race.json').read_text())
    if registry.get('version') != 1 or Path(registry['output_dir']).resolve() != training_run:
        raise ValueError('Invalid RL allocation registry')
    jobs = [job for route in registry['routes'].values() for job in route]
    if not jobs or len(jobs) != len(set(jobs)) or any(not isinstance(j, str) or not j.isdigit() for j in jobs):
        raise ValueError('Invalid RL allocation IDs')
    plan = dict(version=1, live_repo=str(live), config=str(config_path), training_run=str(training_run),
                training_jobs=jobs, questions=len(load_test_prompts(config['TEST_DIR'])),
                pinned={key: config[key] for key in ('MODEL_PATH', 'EVAL_ROOT', 'NUM_SHARDS', 'CONCURRENCY')})
    if Path(config['MODEL_PATH']).resolve() != training_run / 'final':
        raise ValueError('Model must be the selected RL final export')
    validate_config(config, plan)
    campaign = dict(version=1, min_successful_samples=3, concurrency=int(config['CONCURRENCY']),
                    questions=plan['questions'], num_shards=int(config['NUM_SHARDS']),
                    routes={name: dict(settings, root=config['EVAL_ROOT'] + '-' + name, jobs=[])
                            for name, settings in ROUTES.items()})
    for settings in campaign['routes'].values():
        root = Path(settings['root'])
        if root.exists() and any(root.iterdir()):
            raise ValueError('Route results already exist; choose a fresh evaluation root')
    control.mkdir(parents=True, exist_ok=False)
    atomic_json(control / 'plan.json', plan)
    atomic_json(control / 'campaign.json', campaign)
    record = dict(status='submitting', routes={}, commands=[])
    atomic_json(control / 'submission.json', record)

    def queue(stage, dependency, route=None):
        settings = campaign['routes'][route] if route else dict(partition='secondary')
        exports = dict(RL_EVAL_CONTROL=str(control), RL_EVAL_CAMPAIGN=str(control),
                       RL_EVAL_STAGE=stage, RL_EVAL_ROUTE=route or '', RL_EVAL_LIVE_REPO=str(live))
        command = ['sbatch', '--parsable', '--hold', '--requeue', '--open-mode=append',
            '--account=ziyir2-ic', '--partition=' + settings['partition'], '--nodes=1', '--ntasks=1',
            '--job-name=rl008-eval-' + (route or 'merge'), '--dependency=' + dependency,
            '--kill-on-invalid-dep=yes', '--cpus-per-task=' + ('8' if route else '2'),
            '--mem=' + ('192G' if route else '16G'), '--time=' + ('03:30:00' if route else '00:30:00'),
            '--output=' + str(control / ((route or 'merge') + '-%A_%a.out')),
            '--error=' + str(control / ((route or 'merge') + '-%A_%a.err')),
            '--export=ALL,' + ','.join(k + '=' + v for k, v in exports.items())]
        if route:
            command += ['--gres=gpu:' + settings['gpu'] + ':2', '--constraint=' + settings['constraint'],
                        '--signal=TERM@120', f'--array=0-{campaign["num_shards"]-1}%1']
        command.append(str(live / 'scripts/queued_rl_eval.slurm'))
        record['commands'].append(command)
        atomic_json(control / 'submission.json', record)
        reply = subprocess.run(command, check=True, capture_output=True, text=True)
        job = reply.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise ValueError('Ambiguous sbatch response; inspect submission.json before retrying')
        if route:
            settings['jobs'].append(job)
            record['routes'][route] = job
            atomic_json(control / 'campaign.json', campaign)
        else:
            record['merge'] = job
        atomic_json(control / 'submission.json', record)
        return job

    try:
        arrays = [queue('formal', 'afterany:' + ':'.join(jobs), route) for route in campaign['routes']]
        merge = queue('merge', 'afterany:' + ':'.join(arrays))
        # All routes are registered before the first array is released.
        for job in [*arrays, merge]:
            subprocess.run(['scontrol', 'show', 'job', job], check=True, capture_output=True, text=True)
        for job in [merge, *arrays]:
            subprocess.run(['scontrol', 'release', job], check=True, capture_output=True, text=True)
    except Exception:
        record['status'] = 'incomplete_inspect_before_retry'
        atomic_json(control / 'submission.json', record)
        raise
    record['status'] = 'submitted'
    atomic_json(control / 'submission.json', record)
    print(json.dumps(dict(routes=record['routes'], merge=record['merge'], status=record['status']), indent=2))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--training-run', required=True)
    parser.add_argument('--control', required=True)
    args = parser.parse_args()
    submit(args.config, args.training_run, args.control)


if __name__ == '__main__':
    main()
