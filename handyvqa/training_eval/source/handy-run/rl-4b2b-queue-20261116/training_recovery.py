"""Shared training failure gate. Caller must hold locks/2b-training.lock."""
import os
import subprocess
import time
from common import D, atomic, read, resolve_job_configuration


def blocked(source_hash):
    path = D / 'training/blocked.json'
    if not path.exists():
        return False
    return read(path).get('source_manifest_sha256') == source_hash


def job_configuration(deployment):
    return resolve_job_configuration(deployment)


def notify_failure(failure, deployment):
    """Durable local handoff and one best-effort wake-up of the repair session."""
    cfg = job_configuration(deployment)
    thread = cfg.get('repair_notification_thread_id')
    if not thread:
        return
    job = os.environ['SLURM_JOB_ID']
    target = D/'training/repair-notifications'/f'{job}-{failure["source_manifest_sha256"]}.json'
    if target.exists():
        return
    prompt = (f'2B RL recovery notification for campaign {D.name}, Slurm allocation {job}, '
              f'array {os.environ.get("SLURM_ARRAY_JOB_ID")}, task {os.environ.get("SLURM_ARRAY_TASK_ID")}. '
              f'Read durable evidence {target}, {D}/training/blocked.json if present, and current worker and scheduler state. '
              'The user requested retaining this allocation, diagnosing and fixing RL failures, and rerunning. '
              'Reconcile live ownership and checkpoints; deploy repairs under the existing deployment lock and '
              'hash protocol. The retained worker reloads a new source manifest automatically. '
              'Preserve the production recipe and SFT checkpoint. This notification is not evidence of a successful restart.')
    record = dict(status='notification_intent_recorded', observed_unix=time.time(),
                  recipient_thread_id=thread, job=job, failure=failure, notification_prompt=prompt)
    atomic(target, record)
    try:
        result = subprocess.run([cfg['repair_notification_cli'], 'queue', '--thread', thread,
                                 '--message', prompt, '--resume'],
                                capture_output=True, text=True, timeout=20)
        record.update(status='queued_resume_unconfirmed' if result.returncode == 0 else 'notification_failed',
                      returncode=result.returncode, stdout=result.stdout[-4000:], stderr=result.stderr[-4000:])
    except Exception as exc:
        record.update(status='notification_failed_or_uncertain', error=f'{type(exc).__name__}: {exc}')
    atomic(target, record)


def retain_for_repair(deployment, source_hash, status):
    if not job_configuration(deployment).get('retain_training_allocation') or not blocked(source_hash):
        return False
    failure = read(D/'training/blocked.json')
    status('training_failed_allocation_retained', training_failure=failure,
           waiting_for='A repaired source manifest; completed SFT and RL checkpoints are preserved')
    notify_failure(failure, deployment)
    return True


def attempt(train, gpus, deadline, deployment, status, hardware, source_hash):
    try:
        return train(gpus, deadline, deployment, status, hardware=hardware)
    except Exception as exc:
        retain = job_configuration(deployment).get('retain_training_allocation', False)
        failure = dict(source_manifest_sha256=source_hash, job=os.environ['SLURM_JOB_ID'],
                       observed_unix=time.time(), error=f'{type(exc).__name__}: {exc}',
                       disposition=('Retain allocation and checkpoints; wait for deployed repair and retry RL.' if retain else
                                    'Preserve checkpoints; evaluate ready models. Retry training after deployed source repair.'))
        atomic(D / 'training/blocked.json', failure)
        atomic(D / 'training/failures' / f'{time.time_ns()}.json', failure)
        status('training_failed_allocation_retained' if retain else 'training_failed_evaluation_continues', **failure)
        notify_failure(failure, deployment)
        return dict(status='failed', error=failure['error'])
