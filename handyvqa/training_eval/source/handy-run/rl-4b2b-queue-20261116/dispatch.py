"""Reuse only the ten authorized pending jobs, with durable cross-job claims."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import threading
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid
from common import D, R, atomic, digest, read, ready, model_files, proc_identity, run_owned, seconds_left
from common import resolve_job_configuration

def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a+')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    return stream

def complete(path, qid, label, config_hash):
    if not path.exists():
        return False
    record = read(path)
    if (record.get('question_id'), record.get('model_label'), record.get('config_hash')) != (qid, label, config_hash):
        raise ValueError('Committed result provenance mismatch: ' + str(path))
    if record.get('stop_reason') not in ('final_answer', 'final_answer_invalid', 'turn_limit', 'generation_error',
                                       'question_timeout', 'tool_response_error', 'sample_error'):
        raise ValueError('Nonterminal result in committed records: ' + str(path))
    return True

def claim(rows, label, count, config_hash, root=D):
    if (root / 'selection-policy.json').exists():
        from category_selection import balanced_claim
        return balanced_claim(rows, label, count, config_hash, root, complete, lock, read, atomic)
    folder = root / 'results' / label
    (folder / 'records').mkdir(parents=True, exist_ok=True)
    selected, handles = [], []
    try:
        for row in rows:
            qid = row['question_id']
            target = folder / 'records' / (qid + '.json')
            if complete(target, qid, label, config_hash):
                continue
            handle = lock(folder / 'locks' / (qid + '.lock'))
            if handle is None:
                continue
            if complete(target, qid, label, config_hash):
                handle.close()
                continue
            selected.append(qid)
            handles.append(handle)
            if len(selected) == count:
                break
        return selected, handles
    except BaseException:
        for handle in handles:
            handle.close()
        raise

def normalize_allocation_devices(devices, expected):
    # PyTorch 2.8 _CUuuid.__str__ returns the bare 128-bit UUID, while
    # CUDA_VISIBLE_DEVICES and nvidia-smi use the GPU- prefixed form.
    raw = [d.get('uuid') for d in devices]
    context = f'expected={expected}, actual={len(devices)}, raw_uuids={raw!r}'
    if len(devices) != expected:
        raise ValueError('Allocation GPU count mismatch: ' + context)
    normalized = []
    for device in devices:
        value = device.get('uuid')
        body = value[4:] if isinstance(value, str) and value.startswith('GPU-') else value
        try:
            parsed = str(uuid.UUID(body))
            if body.lower() != parsed:
                raise ValueError('UUID must use full canonical 8-4-4-4-12 format')
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError('Allocation GPU UUID format mismatch: ' + context) from exc
        normalized.append(dict(device, raw_uuid=value, uuid='GPU-' + parsed))
    if len({d['uuid'] for d in normalized}) != expected:
        raise ValueError('Allocation GPU UUID duplicate: ' + context)
    return normalized

def allocation(expected):
    job = os.environ['SLURM_JOB_ID']
    detail = subprocess.check_output(['scontrol', 'show', 'job', job], text=True)
    if 'JobState=RUNNING' not in detail or f'UserId={os.environ["USER"]}(' not in detail:
        raise ValueError('Allocation is not a running job owned by this user')
    # Device properties only: no synthetic inference or CUDA test kernel.
    probe = "import torch,json; print(json.dumps([dict(uuid=str(torch.cuda.get_device_properties(i).uuid),name=torch.cuda.get_device_properties(i).name,memory=torch.cuda.get_device_properties(i).total_memory,free=torch.cuda.mem_get_info(i)[0]) for i in range(torch.cuda.device_count())]))"
    devices = json.loads(subprocess.check_output([str(R / 'ovad-evaluation/.venv-policy/bin/python'), '-c', probe], text=True))
    devices = normalize_allocation_devices(devices, expected)
    gpus = [x['uuid'] for x in devices]
    reported = subprocess.check_output(['nvidia-smi', '--id=' + ','.join(gpus),
        '--query-gpu=uuid', '--format=csv,noheader'], text=True)
    verified = [value.strip() for value in reported.splitlines() if value.strip()]
    if len(verified) != expected or set(verified) != set(gpus):
        raise ValueError(f'Allocation GPU UUID cross-check failed: expected={gpus!r}, nvidia_smi={verified!r}')
    return gpus, dict(slurm=detail, devices=devices, verified_gpu_uuids=verified,
                     node=socket.gethostname(), controller=proc_identity(os.getpid()))

def completed_counts(deployment, root=None):
    root = D if root is None else root
    return {label: len(list((root / 'results' / label / 'records').glob('*.json')))
            for label in deployment['models']}

def model_order(deployment, root=None, priority=None, allowed=None):
    counts = completed_counts(deployment, root)
    if allowed is not None:
        if not allowed or len(allowed) != len(set(allowed)) or not set(allowed) <= set(deployment['models']):
            raise ValueError('Explicit evaluation model scope is invalid')
        return [label for label in allowed if counts[label] < deployment.get('questions_per_model', 503)]
    if priority:
        if len(priority) != len(set(priority)) or set(priority) != set(deployment['models']):
            raise ValueError('Evaluation priority must list each configured model once')
        # Finish all committed questions of the first model before dispatching
        # the next, including when another allocation holds its remaining claims.
        for label in priority:
            if counts[label] < deployment.get('questions_per_model', 503):
                return [label]
        return []
    # Once 2B is trained, put its initially empty evaluation ahead of further4B work.
    return sorted(deployment['models'], key=lambda x: (counts[x], x != '4b-rl'))

def longer_training_candidate(worker, root=None, now=None):
    root = D if root is None else root
    now = time.time() if now is None else now
    for path in (root / 'training/candidates').glob('*.json'):
        candidate = read(path)
        if (candidate['worker'] != worker and candidate.get('available_for_training')
                and candidate.get('hardware') == 'a100'
                and 0 <= now - candidate['updated_unix'] <= 120
                and candidate['remaining_seconds'] > 4 * 3600):
            return True
    return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    deployment = read(D / 'deployment.json')
    cfg = resolve_job_configuration(deployment, args.job)
    if args.check_only:
        print(json.dumps(dict(job=args.job, **cfg)))
        return
    actual = os.environ.get('SLURM_ARRAY_JOB_ID') or os.environ.get('SLURM_JOB_ID')
    if actual != args.job or deployment['status'] != 'deployed':
        raise ValueError('Unapproved job or inactive deployment')
    with (R / 'hotfixes/active-evaluation.lock').open('a+') as deployment_lock:
        fcntl.flock(deployment_lock, fcntl.LOCK_SH)
        deployment = read(D / 'deployment.json')
        cfg = resolve_job_configuration(deployment, args.job)
        for relative, value in read(D / 'source-sha256.json').items():
            if digest(D / relative) != value:
                raise ValueError('Deployed source changed: ' + relative)
        for absolute, value in read(D / 'external-sha256.json').items():
            if digest(absolute) != value:
                raise ValueError('External production dependency changed: ' + absolute)
        source_manifest_sha256 = digest(D / 'source-sha256.json')
        config_hash = deployment.get('evaluation_config_hash', source_manifest_sha256)
    worker = os.environ['SLURM_JOB_ID'] + '-' + os.environ.get('SLURM_ARRAY_TASK_ID', 'single')
    worker_dir = D / 'state' / (worker + '-' + uuid.uuid4().hex[:10])
    worker_dir.mkdir(parents=True)
    state = dict(campaign_id=D.name, worker=worker, job=args.job, config_hash=config_hash,
                 source_manifest_sha256=source_manifest_sha256,
                 status='starting', hardware=cfg['hardware'])
    status_lock = threading.Lock()
    def status(phase, **fields):
        with status_lock:
            state.update(status=phase, updated_unix=time.time(), **fields)
            atomic(worker_dir / 'status.json', state)
            print(json.dumps(state), flush=True)
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    allocation_lock = lock(R / 'hotfixes' / f'allocation-{os.environ["SLURM_JOB_ID"]}.execution.lock')
    if allocation_lock is None:
        raise RuntimeError('Allocation already controlled')
    runtime = pool = None
    pending = {}
    startup_claim = None
    lane_models = {}
    train_lock = None
    candidate_path = D / 'training/candidates' / (worker + '.json')
    try:
        deadline = time.monotonic() + seconds_left() - 150
        gpus, evidence = allocation(cfg['gpu_count'])
        status('allocation_verified', allocation=evidence)
        for path in (deployment['models']['4b-rl'], deployment['training_base_model']):
            model_files(path)
        rows = [json.loads(line) for line in (D / 'data/test_prompts.jsonl').read_text().splitlines()]
        if len(rows) != 503 or len({r['question_id'] for r in rows}) != 503:
            raise ValueError('Expected exactly503 unique questions')
        shift = (int(args.job) + int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')) * 5) % len(rows)
        rows = rows[shift:] + rows[:shift]
        training_attempted = False

        def heartbeat():
            atomic(candidate_path, dict(worker=worker, job=os.environ['SLURM_JOB_ID'],
                   node=socket.gethostname(), identity=proc_identity(os.getpid()), hardware=cfg['hardware'],
                   remaining_seconds=deadline-time.monotonic(), updated_unix=time.time(),
                   available_for_training=cfg['training_candidate'] and not pending and not training_attempted
                       and not ready('2b-rl', deployment)))

        def close_runtime():
            nonlocal runtime, pool
            if runtime is not None:
                runtime.close()
                runtime = None
                lane_models.clear()
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
                pool = None

        while deadline - time.monotonic() >= 180:
            cfg = resolve_job_configuration(deployment, args.job)
            heartbeat()
            for future in list(pending):
                if not future.done():
                    continue
                item = pending[future]
                future.result()
                for qid in item['question_ids']:
                    path = D / 'results' / item['label'] / 'records' / (qid + '.json')
                    if not complete(path, qid, item['label'], config_hash):
                        raise RuntimeError('Worker exited without committing ' + qid)
                pending.pop(future)
                for handle in item['handles']:
                    handle.close()
                status('cohort_committed', lane=item['lane'], model=item['label'],
                       question_ids=item['question_ids'], committed=completed_counts(deployment))
            left = deadline - time.monotonic()
            draining = (os.environ.get('HANDY_ALLOCATION_SUPERVISED') == '1'
                        and digest(D / 'source-sha256.json') != source_manifest_sha256)
            if draining:
                status('draining_for_deployed_repair', unfinished_cohorts=len(pending))
                if not pending:
                    status('restart_for_deployed_repair')
                    break  # Reload only after all existing cohorts have committed.
            from training_recovery import (blocked as training_blocked, attempt as attempt_training,
                                           retain_for_repair)
            if (not pending and not ready('2b-rl', deployment)
                    and retain_for_repair(deployment, source_manifest_sha256, status)):
                close_runtime()
                time.sleep(min(30, max(1, deadline-time.monotonic())))
                continue
            if (not pending and not training_attempted and cfg['training_candidate']
                    and not training_blocked(source_manifest_sha256)
                    and not ready('2b-rl', deployment) and left >= 1800):
                prefer_longer = cfg['hardware'] == 'a40' and longer_training_candidate(worker)
                train_lock = None if prefer_longer else lock(D / 'locks/2b-training.lock')
                if train_lock is not None:
                    try:
                        # The preferred job may have committed its first healthy
                        # checkpoint between our initial check and lock acquisition.
                        if not resolve_job_configuration(deployment, args.job)['training_candidate']:
                            status('training_handoff_verified_evaluation_continues')
                            continue
                        # Recheck after acquiring the shared lock: another job may
                        # have just diagnosed a failure in this same source revision.
                        if training_blocked(source_manifest_sha256):
                            training_attempted = True
                            continue
                        close_runtime()  # Training gets exclusive GPU ownership within this allocation.
                        atomic(D / 'training/ownership.json', dict(job=os.environ['SLURM_JOB_ID'],
                               controller=proc_identity(os.getpid()), gpus=gpus, node=socket.gethostname()))
                        from train_pipeline import train
                        outcome = attempt_training(train, gpus, deadline, deployment, status,
                                                   cfg['hardware'], source_manifest_sha256)
                        training_attempted = True
                        status('training_slice_finished', training_outcome=outcome)
                    finally:
                        train_lock.close()
                        train_lock = None
                    continue
            counts = completed_counts(deployment)
            if all(n == 503 for n in counts.values()):
                status('campaign_complete', committed=counts)
                break
            if (cfg.get('evaluation_models') and not pending and not draining
                    and not model_order(deployment, allowed=cfg['evaluation_models'])):
                close_runtime()
                if cfg.get('credit_saving'):
                    status('allocation_released_model_complete', committed=counts)
                    break
                status('allocation_retained_model_complete', committed=counts,
                       evaluation_models=cfg['evaluation_models'])
                time.sleep(min(45, max(1, deadline-time.monotonic())))
                continue
            if left < 1800 and not pending:
                status('allocation_time_budget_reached', committed=counts)
                break
            if left >= 1800 and not draining:
                from eval_runtime import EvaluationRuntime
                if runtime is None:
                    if cfg.get('credit_saving'):
                        # Reserve useful work before loading any resident model.
                        for model in model_order(deployment, allowed=cfg['evaluation_models']):
                            if not ready(model, deployment):
                                raise RuntimeError('Assigned model checkpoint is not ready: ' + model)
                            ids, held = claim(rows, model, deployment['batch_size'], config_hash)
                            if ids:
                                startup_claim = (ids, held, model)
                                break
                        if startup_claim is None:
                            status('allocation_released_no_unclaimed_work', committed=counts)
                            break
                    # Training may have just exited. Re-measure actual free memory
                    # before choosing co-residency, after its process trees stop.
                    gpus, evidence = allocation(cfg['gpu_count'])
                    tools_path = D / 'config' / f'tools-{cfg["hardware"]}-rl.json'
                    runtime = EvaluationRuntime(worker_dir, gpus, cfg['hardware'], evidence['devices'],
                                                deadline, status, tools_path,
                                                **(dict(policy_workers=cfg['policy_workers'],policy_models=list(deployment['models'].values()))
                                                   if cfg.get('policy_workers') else {}))
                    runtime.__enter__()
                    pool = ThreadPoolExecutor(max_workers=len(runtime.lanes))
                busy = {item['lane'] for item in pending.values()}
                for lane in range(len(runtime.lanes)):
                    if lane in busy:
                        continue
                    selected, handles, label = [], [], None
                    priority = cfg.get('evaluation_priority')
                    order = model_order(deployment, priority=priority, allowed=cfg.get('evaluation_models'))
                    sticky = lane_models.get(lane)
                    if sticky and not priority and not cfg.get('evaluation_models'):
                        order = [sticky] + [x for x in order if x != sticky]
                    if (not priority and not cfg.get('evaluation_models') and len(runtime.lanes) > 1 and '2b-rl' not in lane_models.values()
                            and ready('2b-rl', deployment) and counts['2b-rl'] < 503):
                        order = ['2b-rl'] + [x for x in order if x != '2b-rl']
                    if startup_claim is not None:
                        selected, handles, label = startup_claim
                        startup_claim = None
                        order = []
                    for model in order:
                        if ready(model, deployment):
                            selected, handles = claim(rows, model, deployment['batch_size'], config_hash)
                            if selected:
                                label = model
                                break
                    if not selected:
                        continue
                    try:
                        batch = worker_dir / ('batch-' + uuid.uuid4().hex[:12])
                        batch.mkdir()
                        plan = dict(campaign_id=D.name, job=os.environ['SLURM_JOB_ID'], model_label=label,
                                    model=deployment['models'][label], config_hash=config_hash,
                                    source_manifest_sha256=source_manifest_sha256,
                                    run_config=str(D / 'config/vision.json'), dataset=str(D / 'data'),
                                    tools_config=str(D / 'config' / f'tools-{cfg["hardware"]}-rl.json'),
                                    batch_size=deployment['batch_size'], question_ids=selected,
                                    output=str(batch / 'output'), shared_records=str(D / 'results' / label / 'records'),
                                    allocation=evidence)
                        if (D / 'selection-policy.json').exists():
                            plan['selection_policy_sha256'] = digest(D / 'selection-policy.json')
                            plan['selection_policy_path'] = str(D / 'selection-policy.json')
                        if (D / 'allocation-selection.json').exists():
                            plan['allocation_selection_sha256'] = digest(D / 'allocation-selection.json')
                        plan['stage_parallel']=label=='4b-rl' and bool(cfg.get('stage_parallel'))
                        atomic(batch / 'plan.json', plan)
                        future = pool.submit(runtime.run, plan, batch, lane_index=lane)
                        pending[future] = dict(lane=lane, label=label, question_ids=selected, handles=handles)
                        lane_models[lane] = label
                        status('cohort_assigned', lane=lane, model=label, question_ids=selected,
                               plan=str(batch / 'plan.json'))
                    except BaseException:
                        for handle in handles:
                            handle.close()
                        raise
            if pending:
                wait(pending, timeout=min(45, max(1, deadline-time.monotonic())), return_when=FIRST_COMPLETED)
            else:
                if cfg.get('credit_saving'):
                    status('allocation_released_no_unclaimed_work', committed=counts)
                    break
                # Bound this wait by the allocation; no external daemon or polling service.
                status('waiting_for_checkpoint_or_claim_release', committed=counts,
                       two_b_rl_ready=ready('2b-rl', deployment))
                time.sleep(min(45, max(1, deadline-time.monotonic())))
        status('allocation_budget_exhausted' if pending else 'allocation_finished',
               committed=completed_counts(deployment), unfinished_cohorts=len(pending))
    except BaseException as exc:
        status('failed_or_interrupted', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if runtime is not None:
            runtime.close()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        # Claims remain held until every owned evaluation process has stopped.
        if startup_claim is not None:
            for handle in startup_claim[1]:
                handle.close()
        for item in pending.values():
            for handle in item['handles']:
                handle.close()
        if train_lock is not None:
            train_lock.close()
        if candidate_path.exists():
            candidate = read(candidate_path)
            candidate.update(available_for_training=False, finished_unix=time.time())
            atomic(candidate_path, candidate)
        allocation_lock.close()

if __name__ == '__main__':
    main()

