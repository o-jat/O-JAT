#!/usr/bin/env python3
"""Read-only incremental RL audit. Uses saved records; never allocates a GPU."""
import argparse
from collections import Counter,defaultdict
import datetime
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time


class JsonlTail:
    def __init__(self):
        self.positions = {}

    def read(self, path):
        records = []
        with path.open() as stream:
            stream.seek(self.positions.get(str(path), 0))
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line or not line.endswith('\n'):
                    self.positions[str(path)] = start
                    break
                self.positions[str(path)] = stream.tell()
                try:
                    records.append(json.loads(line))
                except ValueError:
                    records.append(dict(_audit_error='Invalid complete JSONL line', path=str(path), offset=start))
        return records


def visual_prefixes(folder):
    """Read up to 256 raw bytes per visual tensor; no tensor-library imports."""
    folder = Path(folder)
    index = folder/'model.safetensors.index.json'
    if index.is_file():
        mapping = json.loads(index.read_text())['weight_map']
    elif (folder/'model.safetensors').is_file():
        mapping = None
    else:
        raise ValueError('No exported safetensors weights')
    filenames = sorted(set(mapping.values())) if mapping else ['model.safetensors']
    result = {}
    for filename in filenames:
        with (folder/filename).open('rb') as stream:
            size = struct.unpack('<Q', stream.read(8))[0]
            header = json.loads(stream.read(size))
            for name, metadata in header.items():
                if name == '__metadata__' or 'visual' not in name.split('.'):
                    continue
                begin, end = metadata['data_offsets']
                stream.seek(8+size+begin)
                result[name] = (metadata['dtype'], metadata['shape'], stream.read(min(256, end-begin)).hex())
    if not result:
        raise ValueError('No visual tensors in exported weights')
    return result


class RunAudit:
    def __init__(self, run, initial_model, coefficient, score):
        self.run, self.initial_model = Path(run), Path(initial_model)
        self.coefficient, self.score = coefficient, score
        self.tail = JsonlTail()
        self.errors = []
        self.stages = defaultdict(lambda:dict(count=0, parser_valid=0, stage_correct=0,
                                              option_correct=0, valid_answer_correct=0, reward_sum=0.,
                                              judge_unscorable=0,optimization_skipped=0))
        self.metrics = {}
        self.checkpoints = {}
        self.initial_prefixes = None
        self.error_count = 0
        self.parser_errors=Counter()

    def error(self, message, **context):
        self.error_count += 1
        if len(self.errors) < 100:
            self.errors.append(dict(message=message, **context))

    def consume_completion(self, row):
        if '_audit_error' in row:
            self.error(row['_audit_error'], path=row['path'], offset=row['offset'])
            return
        try:
            details = self.score(row['response'], row, row['reward_parameters'])
            reward, advantage = row['reward'], row['advantage']
            if not math.isfinite(reward) or not math.isfinite(advantage):
                raise ValueError('Nonfinite reward or advantage')
            if not math.isclose(reward, details['computed_reward'], abs_tol=1e-6, rel_tol=1e-6):
                raise ValueError('Saved reward disagrees with independently rescored reward')
            stage = details['stage']
            if details.get('parser_error'):
                message=details['parser_error'][:240]
                if message in self.parser_errors or len(self.parser_errors)<30:
                    self.parser_errors[message]+=1
            counters = self.stages[stage]
            counters['count'] += 1
            counters['reward_sum'] += reward
            unavailable=isinstance(row.get('judge_result'),dict) and row['judge_result'].get('status')=='unscorable'
            counters['judge_unscorable']+=bool(unavailable)
            counters['optimization_skipped']+=bool(row.get('optimization_skipped'))
            if unavailable and not row.get('optimization_skipped'):
                self.error('Unscorable judge result was not excluded from optimization',step=row.get('policy_step'))
            if row.get('optimization_skipped') and advantage!=0:
                self.error('Excluded completion has a nonzero advantage',step=row.get('policy_step'))
            for key in ('parser_valid','stage_correct','option_correct','valid_answer_correct'):
                counters[key] += bool(details[key])
        except (KeyError, TypeError, ValueError) as exc:
            self.error(str(exc), question_id=row.get('question_id'), step=row.get('policy_step'))

    def consume_metrics(self, row):
        if '_audit_error' in row:
            self.error(row['_audit_error'], path=row['path'], offset=row['offset'])
            return
        if self.coefficient == 0 and any('tool_sft' in key for key in row):
            self.error('Unexpected auxiliary SFT metrics in a pure-GRPO run',step=row.get('step'))
        for key, value in row.items():
            if (isinstance(value, (int,float)) and not math.isfinite(value)) or (
                    isinstance(value, str) and value.lower() in ('nan','inf','-inf','infinity','-infinity')):
                self.error('Nonfinite metric', metric=key, value=value, step=row.get('step'))
        if 'loss/tool_sft_weighted' in row and 'loss/tool_sft' in row:
            sft, weighted = row['loss/tool_sft'], row['loss/tool_sft_weighted']
            if isinstance(sft,(int,float)) and isinstance(weighted,(int,float)):
                if not math.isclose(weighted, self.coefficient*sft, abs_tol=1e-6, rel_tol=1e-5):
                    self.error('Incorrect auxiliary SFT coefficient/scaling', step=row.get('step'))
                if all(isinstance(row.get(k),(int,float)) for k in ('loss','loss/grpo')):
                    if abs(row['loss']-row['loss/grpo']-weighted) > 1e-4:
                        self.error('Combined loss differs from GRPO plus weighted SFT', step=row.get('step'))
        self.metrics = row

    def poll(self):
        for path in sorted((self.run/'rollouts').glob('completions-rank*.jsonl')):
            for row in self.tail.read(path):
                self.consume_completion(row)
        path = self.run/'rollouts/training-metrics.jsonl'
        if path.is_file():
            for row in self.tail.read(path):
                self.consume_metrics(row)
        manifest_path = self.run/'rl_run.json'
        freeze_expected = True  # historical runs used a frozen vision encoder
        if manifest_path.is_file():
            freeze_expected = json.loads(manifest_path.read_text()).get('arguments',{}).get('freeze_vision_encoder',True)
        for path in sorted(self.run.glob('policy-trainability-rank*.json')):
            report = json.loads(path.read_text())
            if report.get('vision_frozen') != freeze_expected:
                self.error('Policy trainability differs from the run manifest',path=str(path))
            if not freeze_expected and report.get('vision_parameters',0)>0:
                if report.get('trainable_vision_parameters') != report['vision_parameters']:
                    self.error('Some policy vision parameters remain frozen',path=str(path))
        for path in sorted(self.run.glob('vision-freeze-rank*.json')):
            report = json.loads(path.read_text())
            if not freeze_expected or not report.get('vision_frozen') or report.get('frozen_vision_tensors',0) == 0:
                self.error('Vision freeze report is invalid', path=str(path))
        for folder in self.run.glob('checkpoint-*'):
            if folder.name in self.checkpoints or not (folder/'checkpoint_complete.json').is_file():
                continue
            try:
                if self.initial_prefixes is None:
                    self.initial_prefixes = visual_prefixes(self.initial_model)
                sample = visual_prefixes(folder)
                unchanged = sample == self.initial_prefixes
                self.checkpoints[folder.name] = dict(visual_tensor_prefixes=len(sample), unchanged=unchanged)
                if freeze_expected and not unchanged:
                    self.error('Frozen vision tensor prefix changed', checkpoint=folder.name)
            except (OSError, ValueError, KeyError) as exc:
                # Rotation can remove an older checkpoint while it is read.
                if folder.exists():
                    self.error('Cannot inspect completed checkpoint', checkpoint=folder.name, error=str(exc))
        complete=False
        if (self.run/'rl_training_complete.json').is_file():
            try:
                from scripts.rl_chunk_state import chunk_mode
                complete=chunk_mode(self.run)=='done'
            except (OSError,ValueError,KeyError,TypeError) as exc:
                self.error('Training completion marker/export validation failed',error=str(exc))
        return dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            run=str(self.run), checked_completions=sum(r['count'] for r in self.stages.values()),
            training_complete=complete,auxiliary_sft_coefficient=self.coefficient,
            stages=dict(self.stages), last_metrics=self.metrics, checkpoint_vision_samples=self.checkpoints,
            error_count=self.error_count, errors=self.errors,
            parser_error_counts=dict(self.parser_errors),
            coefficient_note='Component magnitudes are recorded; GRPO scalar loss is not a gradient-strength measurement.',
            gpu_used=False, read_only=True)


def job_state(job):
    query = subprocess.run(['squeue','-h','-j',job,'-o','%T'],text=True,capture_output=True,timeout=15)
    if query.stdout.strip():
        return query.stdout.strip().splitlines()[0]
    query = subprocess.run(['sacct','-X','-n','-P','-j',job,'--format=State'],
                           text=True,capture_output=True,timeout=15)
    return query.stdout.strip().split('|')[0] if query.stdout.strip() else 'UNKNOWN'


TERMINAL_STATES = ('COMPLETED','CANCELLED','FAILED','TIMEOUT','OUT_OF_MEMORY',
                   'NODE_FAIL','PREEMPTED','BOOT_FAIL','DEPENDENCY','REVOKED')


def tracked_job_states(jobs):
    """Follow both queue routes and their continuations after a loser cancels."""
    query = subprocess.run(['squeue','-h','-j',','.join(jobs),'-o','%i|%T'],
                           text=True,capture_output=True,timeout=15)
    states = dict(line.strip().split('|',1) for line in query.stdout.splitlines() if '|' in line)
    missing = [job for job in jobs if job not in states]
    if missing:
        query = subprocess.run(['sacct','-X','-n','-P','-j',','.join(missing),
                                '--format=JobIDRaw,State'],text=True,capture_output=True,timeout=15)
        for line in query.stdout.splitlines():
            fields = line.strip().split('|')
            if len(fields) >= 2 and fields[0] in missing:
                states[fields[0]] = fields[1]
    return {job:states.get(job,'UNKNOWN') for job in jobs}


def aggregate_job_state(states):
    values = list(states.values())
    for active in ('RUNNING','COMPLETING','PENDING','CONFIGURING','SUSPENDED'):
        if any(value.startswith(active) for value in values):
            return active
    if not values or any(not value.startswith(TERMINAL_STATES) for value in values):
        return 'UNKNOWN'
    return 'FINISHED'


def startup_status(directory,states):
    directory=Path(directory)
    registry=directory.parent/(directory.name+'.queue-race.json')
    if not registry.exists():
        return None
    config=json.loads(registry.read_text())
    minimum=config.get('cancel_after_updates',0)
    if not minimum:
        return None
    result=dict(required_updates=minimum,validated=False,needs_review=False)
    winner_path=registry.with_suffix('.winner.json')
    if not winner_path.exists():
        result['state']='waiting_for_candidate'
        return result
    winner=json.loads(winner_path.read_text())
    result.update(candidate_route=winner['route'],candidate_job=winner['job_id'])
    proof_path=registry.with_suffix('.validated.json')
    if proof_path.exists():
        proof=json.loads(proof_path.read_text())
        result.update(state='validated',validated=True,completed_updates=proof['completed_updates'],
                      scored_completions=proof['scored_completions'])
    else:
        failures={job:states[job] for job in config['routes'][winner['route']] if job in states
                  and states[job].startswith(('FAILED','OUT_OF_MEMORY','NODE_FAIL','TIMEOUT','CANCELLED'))}
        result.update(state='review_required' if failures else 'validating',
                      needs_review=bool(failures),candidate_failures=failures)
    return result


def safe_poll(audit):
    """A partial metadata write or temporary read error must not kill watch mode."""
    try:
        return audit.poll()
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    run=str(audit.run),training_complete=False,read_only=True,gpu_used=False,
                    needs_review=True,poll_error=f'{type(exc).__name__}: {exc}',
                    error_count=audit.error_count,errors=audit.errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--initial-model',required=True)
    parser.add_argument('--source',required=True)
    parser.add_argument('--report',required=True)
    parser.add_argument('--job',required=True)
    parser.add_argument('--additional-jobs',nargs='+',default=[])
    parser.add_argument('--coefficient',type=float,default=.1)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--interval',type=float,default=60)
    args = parser.parse_args()
    sys.path.insert(0,args.source)
    from gu_sft.rl_logging import reward_components
    audit = RunAudit(args.run,args.initial_model,args.coefficient,reward_components)
    report = Path(args.report)
    report.parent.mkdir(parents=True,exist_ok=True)
    while True:
        result = safe_poll(audit)
        finished = False
        try:
            if args.additional_jobs:
                result['job_states'] = tracked_job_states([args.job,*args.additional_jobs])
                result['job_state'] = aggregate_job_state(result['job_states'])
                finished = result['job_state'] == 'FINISHED'
            else:
                result['job_state'] = job_state(args.job)
                finished = result['job_state'].startswith(TERMINAL_STATES)
        except (OSError,subprocess.TimeoutExpired) as exc:
            result['job_state'] = 'UNKNOWN'
            result['scheduler_query_error'] = str(exc)
        result['watcher_pid'] = os.getpid()
        result['all_allocations_finished']=finished
        result['needs_completion_review']=finished and not result['training_complete']
        try:
            result['startup_validation']=startup_status(args.run,result.get('job_states',{}))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            result['startup_validation']=dict(needs_review=True,error=str(exc))
        temporary = report.with_suffix('.tmp')
        temporary.write_text(json.dumps(result,indent=2)+'\n')
        os.replace(temporary,report)
        if not args.watch or finished:
            break
        time.sleep(max(1,args.interval))


if __name__ == '__main__':
    main()
