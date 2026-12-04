#!/usr/bin/env python3
"""Let the first scheduled RL route claim a run and cancel competing routes."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def race_path(directory):
    directory = Path(directory).resolve()
    return directory.parent / (directory.name + ".queue-race.json")


def choose_route(routes, scheduler_rows):
    active = []
    for line in scheduler_rows.splitlines():
        job, state, started = line.strip().split("|")
        if state not in ("RUNNING", "COMPLETING"):
            continue
        for route, jobs in routes.items():
            if job == jobs[0]:
                # Compare Slurm's actual start times, not estimates for pending
                # jobs. Job ID breaks ties when starts share the same second.
                active.append((datetime.datetime.fromisoformat(started), int(job), route))
    if not active:
        raise ValueError("No running first allocation found; refusing to start RL")
    _, job, route = min(active)
    return dict(route=route, job_id=str(job))


def publish_winner(path, candidate):
    """Atomic no-overwrite election on the shared Lustre filesystem."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(candidate, stream)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
        return json.loads(path.read_text())
    finally:
        temporary.unlink(missing_ok=True)


def cancel_active_jobs(job_ids):
    def active():
        result = subprocess.run(["squeue", "--noheader", "--user=" + str(os.getuid()),
                                 "--format=%i"], check=True, capture_output=True, text=True)
        return set(result.stdout.split())
    current = active()
    pending = [job for job in job_ids if job in current]
    if pending:
        result = subprocess.run(["scancel", "--quiet", *pending], capture_output=True, text=True)
        # A loser may finish between squeue and scancel. That is already safe.
        if result.returncode and set(pending).intersection(active()):
            raise RuntimeError(f"Could not cancel competing RL jobs: {result.stderr}")


def registered_states(job_ids):
    if not job_ids:
        return {}
    result=subprocess.run(['squeue','--noheader','--jobs='+','.join(job_ids),
                           '--format=%i|%T'],check=True,capture_output=True,text=True)
    return dict(tuple(part.strip() for part in line.split('|',1))
                for line in result.stdout.splitlines() if '|' in line)


def requeue_running_jobs(job_ids):
    """Return only allocated competitors to the queue; never hold any job."""
    states=registered_states(job_ids)
    for job in job_ids:
        if states.get(job) not in ('RUNNING','CONFIGURING'):
            continue
        subprocess.run(['scontrol','update','JobId='+job,'Requeue=1'],check=True,capture_output=True,text=True)
        result=subprocess.run(['scontrol','requeue',job],capture_output=True,text=True)
        if result.returncode and registered_states([job]).get(job) not in ('PENDING','COMPLETING',None):
            raise RuntimeError(f'Cannot requeue competing allocation {job}: {result.stderr}')
        # A successful self-requeue normally terminates this allocation before
        # returning here. Restore no-auto-requeue if Slurm lets it return.
        subprocess.run(['scontrol','update','JobId='+job,'Requeue=0'],check=True,capture_output=True,text=True)


def release_pending_jobs(job_ids):
    # Compatibility for previously held continuations. Ordinary queued jobs
    # need no release RPC (and some Slurm versions reject that RPC).
    if not job_ids:
        return
    result=subprocess.run(['squeue','--noheader','--jobs='+','.join(job_ids),
        '--format=%i|%T|%r'],check=True,capture_output=True,text=True)
    for line in result.stdout.splitlines():
        job,state,reason=(part.strip() for part in line.split('|',2))
        if state=='PENDING' and reason=='JobHeldUser':
            subprocess.run(['scontrol','release',job],check=True,capture_output=True,text=True)


def validation_path(directory):
    return race_path(directory).with_suffix('.validated.json')


def validated_route(directory,config,winner):
    path=validation_path(directory)
    if not path.exists():
        return False
    record=json.loads(path.read_text())
    if (record.get('version')!=1 or record.get('route')!=winner['route']
            or record.get('job_id')!=winner['job_id'] or record.get('output_dir')!=config['output_dir']
            or record.get('completed_updates',0)<config.get('cancel_after_updates',0)):
        raise ValueError('Invalid startup validation record')
    return True


def guard(directory, job_id):
    """Return False for the losing route before any model or output is opened."""
    config_path = race_path(directory)
    if not config_path.is_file():
        return True
    config = json.loads(config_path.read_text())
    if config["version"] != 1 or Path(config["output_dir"]).resolve() != Path(directory).resolve():
        raise ValueError("Invalid queue race configuration")
    routes = config["routes"]
    all_jobs = [job for jobs in routes.values() for job in jobs]
    if (not routes or any(not jobs for jobs in routes.values())
            or len(set(all_jobs)) != len(all_jobs)
            or any(not isinstance(job, str) or not job.isdigit() for job in all_jobs)):
        raise ValueError("Invalid queue race job list")
    own_route = next((name for name, jobs in routes.items() if job_id in jobs), None)
    if own_route is None:
        raise ValueError(f"Job {job_id} is not registered for this run")
    winner_path = config_path.with_suffix(".winner.json")
    if winner_path.exists():
        winner = json.loads(winner_path.read_text())
    else:
        if job_id != routes[own_route][0]:
            raise ValueError("Continuation has no established winning route")
        first_jobs = ",".join(jobs[0] for jobs in routes.values())
        result = subprocess.run(["squeue", "--noheader", "--jobs=" + first_jobs,
                                 "--format=%i|%T|%S"], check=True, capture_output=True, text=True)
        candidate = choose_route(routes, result.stdout)
        candidate["output_dir"] = config["output_dir"]
        winner = publish_winner(winner_path, candidate)
    if (winner.get("route") not in routes
            or winner.get("job_id") != routes[winner["route"]][0]
            or winner.get("output_dir") != config["output_dir"]):
        raise ValueError("Invalid winning route record")
    if own_route != winner["route"]:
        if config.get('cancel_after_updates',0) and not validated_route(directory,config,winner):
            requeue_running_jobs([job_id])
            print(f"RL queue trial: job {job_id} returned to the queue while {winner['job_id']} completes actual training.",file=sys.stderr)
            return False
        print(f"RL queue race: {winner['route']} job {winner['job_id']} won; job {job_id} exits.", file=sys.stderr)
        return False
    if config.get('cancel_after_updates',0) and not validated_route(directory,config,winner):
        # Leave every pending backup and continuation in the queue unchanged.
        # A concurrently allocated competitor requeues itself before loading a model.
        print(f"RL queue trial: {job_id} starts; all other allocations continue queuing.",file=sys.stderr)
        return True
    # Cancel continuations before the losing head job, so its afterany
    # dependencies do not release unnecessary work. A simultaneously starting
    # loser also reads this winner record and cannot enter training.
    losing_jobs = [job for route, jobs in routes.items() if route != own_route
                   for job in reversed(jobs)]
    if losing_jobs:
        cancel_active_jobs(losing_jobs)
    print(f"RL queue race: winner={winner['route']} job={winner['job_id']}; competing route cancelled.", file=sys.stderr)
    return True
