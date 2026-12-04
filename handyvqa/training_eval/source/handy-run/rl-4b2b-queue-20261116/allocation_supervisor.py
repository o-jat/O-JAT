"""Keep a Slurm allocation alive across bounded, isolated worker failures.

Runs only inside an already authorized job. Never submits, requeues or cancels.
The dispatcher continues to own GPU/sample locks; this parent owns its child
process lineage and will not restart until that lineage has been cleaned up.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from common import D, R, atomic, read, seconds_left, start_owned, stop_owned, scoped_processes
from common import resolve_job_configuration


class StopAllocation(BaseException):
    def __init__(self, signum):
        self.signum = signum


def record_status(root, value):
    """Status I/O must never terminate the process retaining the allocation."""
    root = Path(root)
    try:
        atomic(root/'status.json', value)
    except OSError as exc:
        value = dict(value, status_write_error=f'{type(exc).__name__}: {exc}')
        fallback = Path(os.environ.get('HANDY_SUPERVISOR_FALLBACK_ROOT',
            '/u/ziyir2/accuracy-results/allocation-supervisor-fallback'))
        try:
            atomic(fallback/root.parent.name/root.name/'status.json', value)
        except OSError:
            # Even a second full filesystem must not release the allocation.
            pass
    try:
        print(json.dumps(value), flush=True)
    except (OSError, ValueError):
        # Slurm stdout can be on the same exhausted filesystem as status.json.
        pass


class Supervisor:
    def __init__(self, command, root, deadline, revision, completed, *, bootstrap=False, credit_saving=False,
                 clock=time.monotonic, sleep=time.sleep, launch=start_owned,
                 cleanup=stop_owned, survivors=scoped_processes, env=None, failure_notify=None):
        self.command, self.root, self.deadline = command, Path(root), deadline
        self.revision, self.completed, self.bootstrap = revision, completed, bootstrap
        self.clock, self.sleep, self.launch = clock, sleep, launch
        self.cleanup, self.survivors = cleanup, survivors
        self.env = dict(os.environ if env is None else env)
        self.failure_notify = failure_notify
        self.credit_saving = credit_saving
        self.child = None
        self.revision_seen = None
        self.attempts = 0
        self.next_attempt = 0

    def status(self, phase, **fields):
        value = dict(status=phase, job=os.environ.get('SLURM_JOB_ID'),
                     updated_unix=time.time(), attempts=self.attempts,
                     revision=self.revision_seen, **fields)
        record_status(self.root, value)

    def reap(self):
        if self.child is None:
            return True
        self.cleanup(self.child)
        remaining = self.survivors(self.child.ownership_token)
        if remaining:
            self.status('cleanup_blocked', survivors=list(remaining))
            return False
        self.child = None
        return True

    def run(self):
        try:
            while self.clock() < self.deadline:
                try:
                    # A cleanup exception or surviving orphan must never admit
                    # another child to the same GPU allocation.
                    if self.child is not None and not self.reap():
                        self.sleep(min(30, max(0, self.deadline-self.clock())))
                        continue
                    revision = self.revision()
                    if revision != self.revision_seen:
                        self.revision_seen, self.attempts, self.next_attempt = revision, 0, 0
                    if self.completed():
                        self.status('campaign_complete')
                        return 0
                    if self.deadline-self.clock() < 1800:
                        if self.credit_saving:
                            self.status('allocation_released_near_deadline')
                            return 0
                        self.status('allocation_retained_near_deadline')
                        self.sleep(min(30, max(0, self.deadline-self.clock())))
                        continue
                    if self.attempts >= 2 or self.clock() < self.next_attempt:
                        self.status('allocation_retained_awaiting_repair' if self.attempts >= 2
                                    else 'restart_backoff')
                        self.sleep(min(30, max(0, self.deadline-self.clock())))
                        continue
                    self.attempts += 1
                    self.status('starting_worker', command=self.command)
                    self.child = self.launch(self.command, cwd=D, env=self.env,
                                             start_new_session=True)
                    self.status('worker_running', pid=self.child.pid)
                    while self.child.poll() is None and self.clock() < self.deadline:
                        self.sleep(min(30, max(0, self.deadline-self.clock())))
                    code = self.child.poll()
                    self.status('worker_exited', exit_code=code)
                    cleaned = self.reap()
                    if code not in (0, None) and self.failure_notify is not None:
                        self.failure_notify(code)
                    if self.credit_saving:
                        self.status('allocation_released_after_worker', exit_code=code, cleaned=cleaned)
                        return code if cleaned and code is not None and code >= 0 else 1
                    if cleaned and code == 0 and self.bootstrap:
                        self.status('bootstrap_complete')
                        return 0
                    if cleaned and self.completed():
                        self.status('campaign_complete')
                        return 0
                    # Both unexpected success and nonzero exits are recoverable.
                    # Source changes permit a fresh pair of attempts in place.
                    self.next_attempt = self.clock() + 60
                except Exception as exc:
                    if self.credit_saving:
                        self.status('allocation_released_error', error=f'{type(exc).__name__}: {exc}')
                        return 1
                    self.status('supervisor_error_allocation_retained',
                                error=f'{type(exc).__name__}: {exc}')
                    self.next_attempt = self.clock() + 60
                    self.sleep(min(30, max(0, self.deadline-self.clock())))
            self.status('allocation_deadline_reached')
            return 0
        finally:
            if self.child is not None:
                self.cleanup(self.child)


def source_revision(bootstrap=None):
    paths = [D / 'source-sha256.json', D / 'external-sha256.json']
    if bootstrap:
        paths.append(Path(bootstrap))
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def campaign_complete():
    deployment = read(D / 'deployment.json')
    expected = {json.loads(line)['question_id'] for line in
                (D / 'data/test_prompts.jsonl').read_text().splitlines()}
    fingerprint = deployment.get('evaluation_config_hash')
    if len(expected) != 503 or not fingerprint:
        return False
    for label in deployment['models']:
        for qid in expected:
            path = D / 'results' / label / 'records' / (qid + '.json')
            if not path.exists():
                return False
            value = read(path)
            if ((value.get('question_id'), value.get('model_label'), value.get('config_hash'))
                    != (qid, label, fingerprint) or value.get('stop_reason') not in
                    ('final_answer', 'final_answer_invalid', 'turn_limit', 'generation_error', 'question_timeout',
                     'tool_response_error', 'sample_error')):
                return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--bootstrap')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.check_only:
        return subprocess.call([sys.executable, str(D / 'dispatch.py'), '--job', args.job, '--check-only'])
    actual = os.environ.get('SLURM_ARRAY_JOB_ID') or os.environ.get('SLURM_JOB_ID')
    if actual != args.job or args.job not in read(D / 'deployment.json')['jobs']:
        raise ValueError('Supervisor requires an authorized matching Slurm allocation')
    credit_saving = bool(resolve_job_configuration(read(D / 'deployment.json'), args.job).get('credit_saving'))
    job = os.environ['SLURM_JOB_ID']
    lock_path = R / 'hotfixes' / f'allocation-{job}.supervisor.lock'
    root = D / 'supervisors' / job / ('bootstrap' if args.bootstrap else 'dispatch')
    while True:
        try:
            handle = lock_path.open('a+')
            break
        except OSError as exc:
            if credit_saving:
                raise
            record_status(root, dict(status='allocation_retained_waiting_for_lock_storage',
                                     job=job, updated_unix=time.time(), error=str(exc)))
            time.sleep(30)
    with handle:
        # Do not run two children even if a second entrypoint is accidentally called.
        fcntl.flock(handle, fcntl.LOCK_EX | (fcntl.LOCK_NB if credit_saving else 0))
        def stop(signum, frame):
            raise StopAllocation(signum)
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, stop)
        # If Slurm is temporarily unavailable retain the allocation and retry.
        while True:
            try:
                deadline = time.monotonic() + seconds_left() - 60
                break
            except Exception as exc:
                if credit_saving:
                    raise
                record_status(root, dict(status='waiting_for_scheduler', error=str(exc),
                                         updated_unix=time.time(), job=job))
                time.sleep(30)
        env = dict(os.environ, HANDY_ALLOCATION_SUPERVISED='1')
        if args.bootstrap:
            allowed = {str(R / folder / 'build-on-start.sh') for folder in
                       ('partition-single-a100-20261113', 'partition-backup-20261112')}
            if str(Path(args.bootstrap).resolve()) not in allowed:
                raise ValueError('Unexpected bootstrap entrypoint')
            command = ['bash', args.bootstrap]
            env['HANDY_SUPERVISED_BOOTSTRAP'] = '1'
        else:
            command = [sys.executable, str(D / 'dispatch.py'), '--job', args.job]
        def notify_worker_failure(code):
            from training_recovery import notify_failure
            deployment = read(D/'deployment.json')
            if resolve_job_configuration(deployment, args.job).get('retain_training_allocation'):
                notify_failure(dict(
                    source_manifest_sha256=hashlib.sha256((D/'source-sha256.json').read_bytes()).hexdigest(),
                    job=job, observed_unix=time.time(), error=f'Supervised worker exited {code}',
                    supervisor_status=str(root/'status.json'),
                    disposition='Allocation retained; inspect worker logs and repair before retrying.'), deployment)
        return Supervisor(command, root, deadline, lambda: source_revision(args.bootstrap),
                          (lambda: False) if args.bootstrap else campaign_complete,
                          bootstrap=bool(args.bootstrap), credit_saving=credit_saving, env=env, failure_notify=notify_worker_failure).run()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except StopAllocation as exc:
        sys.exit(128 + exc.signum)
