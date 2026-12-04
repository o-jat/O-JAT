#!/usr/bin/env python3
"""Finish one allocation without treating a checkpointed pause as a finished epoch."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gu_sft.rl_checkpoint import is_complete_checkpoint
from scripts.rl_chunk_state import mark_done
from scripts.rl_queue_race import race_path,cancel_active_jobs,release_pending_jobs,validation_path


def cancel_finished_route_tails(directory,job):
    registry=race_path(directory)
    if not registry.exists():
        return
    config=json.loads(registry.read_text())
    if config.get('version')!=1 or Path(config['output_dir']).resolve()!=Path(directory).resolve():
        raise ValueError('Invalid queue registry while finishing training')
    jobs=next((jobs for jobs in config['routes'].values() if job in jobs),None)
    if jobs is None:
        raise ValueError('Finished allocation is not registered for this run')
    cancel_active_jobs(list(reversed(jobs[jobs.index(job)+1:])))


def release_next_trial_allocation(directory,job):
    registry=race_path(directory)
    if not registry.exists() or validation_path(directory).exists():
        return
    config=json.loads(registry.read_text())
    if not config.get('cancel_after_updates',0):
        return
    if config.get('version')!=1 or Path(config['output_dir']).resolve()!=Path(directory).resolve():
        raise ValueError('Invalid startup queue registry')
    jobs=next((jobs for jobs in config['routes'].values() if job in jobs),None)
    if jobs is None:
        raise ValueError('Paused allocation is not registered')
    index=jobs.index(job)+1
    if index<len(jobs):
        release_pending_jobs([jobs[index]])


def finish_allocation(directory,job):
    directory = Path(directory)
    path = directory/f'allocation-paused-{job}.json'
    if not path.exists():
        mark_done(directory)
        cancel_finished_route_tails(directory,job)
        return 'done'
    pause = json.loads(path.read_text())
    checkpoint = directory/f"checkpoint-{pause['step']}"
    if (pause['job_id'] != job or pause['checkpoint'] != checkpoint.name
            or pause['step'] >= pause['max_steps'] or not is_complete_checkpoint(checkpoint)):
        raise ValueError('Invalid allocation pause checkpoint')
    print(f"Allocation {job} paused at step {pause['step']}; next allocation resumes {checkpoint.name}")
    release_next_trial_allocation(directory,job)
    return 'paused'


if __name__ == '__main__':
    finish_allocation(sys.argv[1],os.environ['SLURM_JOB_ID'])
