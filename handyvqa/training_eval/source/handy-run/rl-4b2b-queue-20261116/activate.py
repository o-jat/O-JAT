"""Activate queue routing only while every authorized submission remains pending."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from common import D, R, atomic, read, digest

def field(text, name):
    return re.search(r'(?:^|\s)' + re.escape(name) + r'=(\S+)', text).group(1)

def main():
    deployment = read(D / 'deployment.json')
    if deployment['status'] != 'preparing':
        raise RuntimeError('Already activated; reconcile before another deployment')
    with (R / 'hotfixes/active-evaluation.lock').open('a+') as shared:
        fcntl.flock(shared, fcntl.LOCK_EX)
        before = {}
        for job, cfg in deployment['jobs'].items():
            detail = subprocess.check_output(['scontrol', 'show', 'job', job], text=True)
            saved = (D / 'backups' / f'slurm-{job}.txt').read_text()
            if field(detail, 'JobState') != 'PENDING' or field(detail, 'UserId') != 'ziyir2(95867)':
                raise RuntimeError('Job no longer pending or no longer owned: ' + job)
            names = ['SubmitTime', 'EligibleTime', 'ReqTRES', 'TimeLimit', 'Partition', 'Command', 'Dependency']
            if 'ArrayJobId=' in saved:
                names += ['ArrayTaskId', 'ArrayTaskThrottle']
            for name in names:
                if field(detail, name) != field(saved, name):
                    raise RuntimeError(f'Concurrent scheduler change: {job} {name}')
            before[job] = {name: field(detail, name) for name in names}
        routes = {
            R / 'partition-single-a100-20261113/single-jobs-20261113/run-single.py':
                [j for j in deployment['jobs'] if j.startswith('238867')],
            R / 'partition-backup-20261112/worker.py':
                [j for j in deployment['jobs'] if j.startswith('238475')],
            R / 'policy-evaluation/run.py': ['23731408', '23833743'],
            R / 'policy-evaluation-original/run.py': ['23812663'],
            R / 'ovad-evaluation/run.py': ['23731409'],
        }
        hooks = []
        for index, (path, jobs) in enumerate(routes.items()):
            original = path.read_text()
            if str(D / 'dispatch.py') in original:
                raise RuntimeError('Hook already present; reconcile first')
            audited = read(D / 'backups/queue-audit-agent.json')['entrypoints'][str(path)]['sha256']
            if digest(path) != audited:
                raise RuntimeError('Entrypoint changed since the queue audit: ' + str(path))
            backup = D / 'backups' / f'entrypoint-{index}.py'
            shutil.copy2(path, backup)
            prefix = (
                '# Authorized RL-only503-question queue; persistent servers and resumable2B training.\n'
                "if __name__ == '__main__':\n"
                '    import os as _q42_os, sys as _q42_sys\n'
                "    _q42_job = _q42_os.environ.get('SLURM_ARRAY_JOB_ID') or _q42_os.environ.get('SLURM_JOB_ID')\n"
                f'    if _q42_job in {tuple(jobs)!r}:\n'
                "        _q42_check = ['--check-only'] if '--check-only' in _q42_sys.argv else []\n"
                f"        _q42_os.execv(_q42_sys.executable, [_q42_sys.executable, {str(D / 'dispatch.py')!r}, '--job', _q42_job] + _q42_check)\n\n"
            )
            shebang = original.splitlines()[0] + "\n" if original.startswith("#!") else ""
            candidate = shebang + prefix + original
            compile(candidate, str(path), 'exec')
            hooks.append((path, candidate, backup))
        external = [Path(deployment['training_data']), R / 'policy-evaluation/config/graph-config.yaml', R / 'env.sh']
        for hw in ('a100', 'a40'):
            route = R / ('partition-single-a100-20261113' if hw == 'a100' else 'partition-backup-20261112')
            external += [route / 'env.sh', route / 'build-on-start.sh', route / 'tools-python.sh']
        for model_path in (deployment['training_base_model'], deployment['models']['4b-rl']):
            model = Path(model_path)
            external += [p for p in model.iterdir() if p.is_file() and p.suffix in ('.json', '.jinja')]
        atomic(D / 'external-sha256.json', {str(p): digest(p) for p in external})
        deployment.update(status='deployed', deployed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        atomic(D / 'deployment.json', deployment)
        sources = []
        for directory in ('code', 'training-code', 'tool-repo', 'config', 'data'):
            sources += [p for p in (D / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
        sources += list(D.glob('*.py'))
        sources += [D / name for name in ('deployment.json', 'external-sha256.json', '2b-source.json')]
        atomic(D / 'source-sha256.json', {str(p.relative_to(D)): digest(p) for p in sorted(sources)})
        applied = []
        try:
            for path, candidate, backup in hooks:
                if digest(path) != digest(backup):
                    raise RuntimeError('Entrypoint changed during preparation: ' + str(path))
                tmp = path.with_name(path.name + '.rl-4b2b.tmp')
                tmp.write_text(candidate)
                shutil.copymode(path, tmp)
                os.replace(tmp, path)
                applied.append(str(path))
            pointer = R / 'hotfixes/active-evaluation.json'
            value = read(pointer)
            value.setdefault('queued_deployments', {})[D.name] = dict(
                manifest=str(D / 'deployment.json'), jobs=list(deployment['jobs']),
                models=list(deployment['models']), status='deployed_pending_allocation',
                owner_thread_id=deployment['owner_thread_id'], source_manifest_sha256=digest(D / 'source-sha256.json'))
            previous = value['queued_deployments'].get('pending-4b2b-20261116')
            if previous:
                previous.update(status='superseded_before_execution', superseded_by=str(D / 'deployment.json'))
            atomic(pointer, value)
        finally:
            atomic(D / 'activation.json', dict(applied_entrypoints=applied, expected_entrypoints=len(hooks),
                   scheduler_before=before, deployed_utc=deployment['deployed_utc'],
                   source_manifest_sha256=digest(D / 'source-sha256.json'),
                   entrypoint_hashes={str(path): digest(path) for path, _, _ in hooks}))
        print(json.dumps(dict(activated=True, jobs=list(deployment['jobs']), entrypoints=applied)))

if __name__ == '__main__':
    main()
