"""CPU-only deployment checks, durable status, and owned process cleanup."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

D = Path(__file__).resolve().parent
R = D.parent

def resolve_job_configuration(deployment, job=None, task=None):
    """Apply an exact array-task override without changing sibling tasks."""
    job = job or os.environ.get('SLURM_ARRAY_JOB_ID') or os.environ.get('SLURM_JOB_ID')
    if task is None:
        task = os.environ.get('SLURM_ARRAY_TASK_ID')
    base = deployment.get('jobs', {}).get(str(job), {})
    result = {key: value for key, value in base.items() if key != 'task_overrides'}
    if task is not None:
        result.update(base.get('task_overrides', {}).get(str(task), {}))
    if result.get('training_candidate') and result.get('yield_training_after_job'):
        from training_handoff import successful_training_job
        if successful_training_job(result['yield_training_after_job'],
                                   result.get('handoff_minimum_steps', 5), root=D):
            result.update(training_candidate=False, retain_training_allocation=False,
                          training_handoff_verified=True)
    return result

def read(path):
    return json.loads(Path(path).read_text())

def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def model_files(path):
    path = Path(path)
    required = ['config.json', 'tokenizer_config.json', 'preprocessor_config.json']
    index = path / 'model.safetensors.index.json'
    if index.exists():
        required += [index.name] + sorted(set(read(index)['weight_map'].values()))
    else:
        required += ['model.safetensors']
    sizes = {name: (path / name).stat().st_size for name in required}
    if not all(sizes.values()):
        raise ValueError('Empty model file: ' + str(path))
    # Validate safetensors headers and tensor byte ranges without loading weights.
    for name in required:
        if not name.endswith('.safetensors'):
            continue
        with (path / name).open('rb') as stream:
            n = int.from_bytes(stream.read(8), 'little')
            if not 0 < n < 100_000_000:
                raise ValueError('Invalid safetensors header')
            header = json.loads(stream.read(n))
        end = max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
        if end + n + 8 != sizes[name]:
            raise ValueError('Truncated model shard: ' + name)
    return sizes

def ready(label, deployment):
    path = Path(deployment['models'][label])
    if label == '2b-rl':
        marker = D / 'training/rl-ready.json'
        if not marker.exists():
            return False
        saved = read(marker)
        if saved['files'] != model_files(path):
            raise ValueError('Published RL model changed')
    return (path / 'config.json').exists()

def proc_identity(pid):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        fields = raw[raw.rindex(')') + 2:].split()
        return {'pid': int(pid), 'ppid': int(fields[1]), 'start_ticks': fields[19]}
    except (OSError, ValueError, IndexError):
        return None

def descendants(pid):
    processes = [proc_identity(p.name) for p in Path('/proc').iterdir() if p.name.isdigit()]
    result = {}
    parents = {pid}
    while True:
        found = [p for p in processes if p and p['ppid'] in parents and p['pid'] not in result]
        if not found:
            break
        for p in found:
            result[p['pid']] = p
        parents.update(result)
    return result

def start_owned(*args, **kwargs):
    """Tag an owned process tree so children remain identifiable after a crash."""
    env = dict(kwargs.get('env', os.environ))
    lineage = json.loads(env.get('HANDY_PROCESS_ANCESTORS', '[]'))
    token = uuid.uuid4().hex
    env['HANDY_PROCESS_ANCESTORS'] = json.dumps(lineage + [token])
    kwargs['env'] = env
    child = subprocess.Popen(*args, **kwargs)
    child.ownership_token = token
    child.start_identity = proc_identity(child.pid)
    return child

def scoped_processes(token):
    found = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid != os.getuid():
                continue
            values = (path / 'environ').read_bytes().split(b'\0')
            raw = next((v.split(b'=', 1)[1] for v in values if v.startswith(b'HANDY_PROCESS_ANCESTORS=')), b'[]')
            if token in json.loads(raw):
                identity = proc_identity(path.name)
                if identity:
                    found[identity['pid']] = identity
        except (OSError, ValueError, StopIteration):
            continue
    return found

def stop_owned(child):
    token = getattr(child, 'ownership_token', None)
    owned = scoped_processes(token) if token else descendants(child.pid) if child.poll() is None else {}
    identity = getattr(child, 'start_identity', None) or (proc_identity(child.pid) if child.poll() is None else None)
    if child.poll() is None and identity:
        owned[child.pid] = identity
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if token:
            owned.update(scoped_processes(token))
        for pid, identity in reversed(list(owned.items())):
            current = proc_identity(pid)
            if current and current['start_ticks'] == identity['start_ticks']:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
        try:
            child.wait(timeout=30 if sig == signal.SIGTERM else 10)
        except subprocess.TimeoutExpired:
            continue
        # Still terminate any surviving descendants after the leader exits.
        if sig == signal.SIGKILL:
            break

def run_owned(command, *, env, cwd, log, deadline):
    with Path(log).open('a') as stream:
        child = start_owned(command, env=env, cwd=cwd, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        atomic(str(log) + '.process.json', dict(command=command, identity=proc_identity(child.pid),
               controller=proc_identity(os.getpid()), job=os.environ['SLURM_JOB_ID']))
        try:
            code = child.wait(timeout=max(1, deadline - time.monotonic()))
            if code:
                raise RuntimeError(f'Production process exited {code}; see {log}')
        finally:
            stop_owned(child)

def seconds_left():
    value = subprocess.check_output(['squeue', '-h', '-j', os.environ['SLURM_JOB_ID'], '-o', '%L'], text=True).strip().splitlines()[0]
    days, sep, clock = value.partition('-')
    if not sep:
        clock, days = days, '0'
    return int(days) * 86400 + sum(int(x) * 60 ** i for i, x in enumerate(reversed(clock.split(':'))))
