"""Read-only Slurm audit with bounded polling, durable alerts and optional user email."""
import argparse
from datetime import datetime, timezone
from email.message import EmailMessage
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

from gu_sft.rollout import atomic_json

FIELDS = ['job_id','name','state','exit_code','elapsed','nodes','start','end','stdout','stderr']
ACTIVE = {'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED','RESIZING','REQUEUED'}
FAILED = {'FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','PREEMPTED','CANCELLED'}
ERROR = re.compile(r'Traceback \(most recent call last\)|RuntimeError:|CUDA error:|OutOfMemoryError:|No CUDA GPUs|oom-kill|slurmstepd: error:|srun: error:|AssertionError:', re.I)


def now():
    return datetime.now(timezone.utc).isoformat()


def redact(text):
    text = re.sub(r'(?i)((?:api[_-]?key|access[_-]?token|authorization|password)\s*[:=]\s*)\S+', r'\1[REDACTED]', text)
    return re.sub(r'\b(?:hf_|sk-)[A-Za-z0-9_-]{12,}', '[REDACTED]', text)


def command(args):
    p = subprocess.run(args, capture_output=True, text=True, timeout=45)
    if p.returncode:
        raise RuntimeError(redact(p.stderr.strip()))
    return p.stdout


def log_path(template, job_id):
    parts = job_id.split('_', 1)
    return template.replace('%j', job_id).replace('%A', parts[0]).replace('%a', parts[1] if len(parts)>1 else '4294967294')


def log_errors(path):
    path = Path(path)
    if not path.is_file():
        return []
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size-65536))
        tail = stream.read().decode(errors='replace')
    return [redact(line[:1500]) for line in tail.splitlines() if ERROR.search(line)][-12:]


def read_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def check_job(job, sft_root, baseline_root):
    issues = []
    state = job['state'].split()[0].rstrip('+')
    if state in FAILED:
        issues.append('slurm_' + state.lower())
    if job.get('reason') == 'DependencyNeverSatisfied':
        issues.append('dependency_never_satisfied')
    errors = {}
    for key in ('stdout','stderr'):
        if job.get(key):
            job[key] = log_path(job[key], job['job_id'])
            lines = log_errors(job[key])
            if lines:
                errors[key] = lines
    if errors:
        issues.append('error_in_log_requires_review')
    if state in {'RUNNING','COMPLETED'}:
        record_root = None
        if job['name'].startswith('qwen32b-val'):
            record_root = baseline_root/'records'
        elif job['name'] == 'handyvqa-sft-eval' and '_' in job['job_id']:
            record_root = sft_root/('shard-'+job['job_id'].split('_')[1])/'records'
        if record_root is not None:
            bad = []
            for path in record_root.glob('*.json'):
                record = read_json(path)
                if record.get('error') or record.get('valid') is False:
                    bad.append(record.get('question_id',path.stem))
            if bad:
                issues.append('evaluation_records_need_review')
                errors['question_ids'] = sorted(bad)
    if state == 'COMPLETED':
        if job['name'].startswith('qwen32b-val'):
            progress = read_json(baseline_root/'progress.json')
            metrics = read_json(baseline_root/'metrics.json')
            if not progress or not progress.get('complete') or progress.get('completed') != 545 or not metrics:
                issues.append('completed_job_has_incomplete_baseline_results')
        if job['name'] == 'handyvqa-val545-smoke':
            report = read_json(sft_root/'gpu-smoke-validation.json')
            submit = read_json(sft_root/'formal-submission.json')
            if not report or report.get('passed') is not True:
                issues.append('completed_smoke_missing_pass_evidence')
            if not submit or submit.get('status') != 'submitted':
                issues.append('formal_array_not_submitted_after_smoke')
        if job['name'] == 'handyvqa-sft-eval' and '_' in job['job_id']:
            shard = job['job_id'].split('_')[1]
            progress = read_json(sft_root/f'shard-{shard}'/'progress.json')
            if not progress or not progress.get('complete'):
                issues.append('completed_shard_has_missing_questions')
    return dict(job, issues=issues, log_errors=errors)


def audit(config):
    format_ = 'JobID,JobName,State,ExitCode,Elapsed,NodeList,Start,End,StdOut,StdErr'
    output = command(['sacct','--array','-X','-n','-P','-u',config['user'],'-S',config['since'],'--format='+format_])
    if config.get('tracked_jobs'):
        output += '\n' + command(['sacct','--array','-X','-n','-P','-j',','.join(config['tracked_jobs']),
                                  '--format='+format_])
    jobs = {}
    for line in output.splitlines():
        values = line.split('|')
        if len(values) == len(FIELDS) and re.fullmatch(r'\d+(?:_\d+)?', values[0]):
            jobs[values[0]] = dict(zip(FIELDS, values))
    queue = command(['squeue','--array','-h','-u',config['user'],'-o','%i|%j|%T|%R'])
    for line in queue.splitlines():
        job_id, name, state, reason = line.split('|',3)
        job = jobs.setdefault(job_id, dict(job_id=job_id, name=name))
        job.update(state=state, reason=reason)
    checked = [check_job(job, Path(config['sft_root']), Path(config['baseline_root'])) for job in jobs.values()]
    for job in checked:
        if job['job_id'] in config.get('intentional_cancellations',[]) and job['state'].startswith('CANCELLED'):
            job['issues'] = [i for i in job['issues'] if i != 'slurm_cancelled']
            job['intentional_cancellation'] = True
    domains = {}
    for key in ('sft_root','baseline_root'):
        root = Path(config[key])
        domains[key] = read_json(root/'domain-export.json')
    return dict(checked_at=now(), jobs=checked, domains=domains,
                formal_submission=read_json(Path(config['sft_root'])/'formal-submission.json'))


def deliver(email, event):
    if not email or '\n' in email or '\r' in email or not re.fullmatch(r'[^\s@]+@[^\s@]+', email):
        raise ValueError('A valid user-provided alert email is required')
    msg = EmailMessage()
    msg['To'] = email
    msg['Subject'] = 'Slurm job problem: ' + str(event.get('job_id','monitor'))
    msg.set_content(json.dumps(event, indent=2, ensure_ascii=False))
    p = subprocess.run(['/usr/sbin/sendmail','-t','-oi'], input=msg.as_string(), capture_output=True, text=True, timeout=30)
    if p.returncode:
        raise RuntimeError(redact(p.stderr.strip()))


def cycle(config, directory):
    directory = Path(directory)
    state = read_json(directory/'state.json') or dict(initialized=False, events={})
    try:
        report = audit(config)
        candidates = [dict(job_id=j['job_id'], name=j['name'], state=j['state'], issues=j['issues'],
                           log_errors=j['log_errors'], stdout=j.get('stdout'), stderr=j.get('stderr'))
                      for j in report['jobs'] if j['issues']]
    except Exception as exc:
        report = dict(checked_at=now(), monitor_error=redact(f'{type(exc).__name__}: {exc}'), jobs=[])
        candidates = [dict(job_id='monitor', state='ERROR', issues=[report['monitor_error']])]
    for item in candidates:
        key = hashlib.sha256(json.dumps({k:v for k,v in item.items() if k!='log_errors'}, sort_keys=True).encode()).hexdigest()
        if key not in state['events']:
            # Known failures in the first audit are recorded and reported to the
            # user now; alert on subsequent newly observed problems.
            state['events'][key] = dict(item, first_seen=now(), notify=state['initialized'], delivered=False)
    for event in state['events'].values():
        if event['notify'] and not event['delivered'] and config.get('alert_email'):
            try:
                deliver(config['alert_email'], event)
                event.update(delivered=True, delivered_at=now())
                event.pop('delivery_error',None)
            except Exception as exc:
                event['delivery_error'] = redact(str(exc))
    state.update(initialized=True, last_check=report['checked_at'])
    report.update(notification_email_configured=bool(config.get('alert_email')),
                  pending_alerts=sum(e['notify'] and not e['delivered'] for e in state['events'].values()))
    atomic_json(directory/'state.json', state)
    atomic_json(directory/'latest.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    config_path=Path(args.config).resolve()
    config=read_json(config_path)
    directory=Path(config['output_dir']); directory.mkdir(parents=True,exist_ok=True)
    if args.once:
        print(json.dumps(cycle(config,directory),indent=2));return
    with (directory/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.monotonic()+config.get('max_hours',168)*3600
        atomic_json(directory/'watcher.json',dict(pid=os.getpid(),hostname=socket.gethostname(),started_at=now(),
                    interval_seconds=config.get('interval_seconds',300),max_hours=config.get('max_hours',168),status='running'))
        idle_polls=0
        while time.monotonic()<deadline:
            config=read_json(config_path)  # Notification settings can be added without restarting.
            report=cycle(config,directory)
            active=any(j['state'].split()[0] in ACTIVE for j in report['jobs'])
            idle_polls=0 if active or report.get('monitor_error') else idle_polls+1
            print(json.dumps(dict(checked_at=report['checked_at'],jobs=len(report['jobs']),active=active,
                                 problems=sum(bool(j['issues']) for j in report['jobs']),pending_alerts=report['pending_alerts'])),flush=True)
            if idle_polls>=2:
                break
            time.sleep(config.get('interval_seconds',300))
        record=read_json(directory/'watcher.json');record.update(status='stopped',stopped_at=now(),
                          reason='all_jobs_terminal' if idle_polls>=2 else 'monitor_time_limit')
        atomic_json(directory/'watcher.json',record)


if __name__=='__main__':
    main()
