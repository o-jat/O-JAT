#!/usr/bin/env python3
"""Observe actual RL logs/checkpoints on CPU; never submit inputs or stop training."""
import argparse
from collections import Counter, defaultdict
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gu_sft.rl_paper_rewards import paper_reward_components
from gu_sft.rl_checkpoint import is_complete_checkpoint


def alive(pid):
    try:
        return (Path('/proc') / str(pid) / 'stat').read_text().split()[2] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


class Audit:
    def __init__(self, launch):
        self.launch = launch
        self.output = Path(launch['checkpoint_directory'])
        self.logs = Path(launch['launch_log']).parent
        self.positions = {}
        self.counts = Counter()
        self.ranks = Counter()
        self.groups = defaultdict(list)
        self.errors = []
        self.metrics = {}
        self.checkpoints = {}
        self.manifest = None

    def records(self, path):
        try:
            with path.open('rb') as stream:
                stream.seek(self.positions.get(str(path), 0))
                while True:
                    start = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith(b'\n'):
                        self.positions[str(path)] = start
                        break
                    self.positions[str(path)] = stream.tell()
                    if line.strip():
                        yield json.loads(line)
        except FileNotFoundError:
            return

    def error(self, message):
        self.counts['audit_errors'] += 1
        if len(self.errors) < 20:
            self.errors.append(message)

    def poll(self):
        manifest_path = self.output / 'rl_run.json'
        if self.manifest is None and manifest_path.is_file():
            self.manifest = json.loads(manifest_path.read_text())
        for rank in range(4):
            for row in self.records(self.output / 'rollouts' / f'completions-rank{rank}.jsonl'):
                self.counts['completions'] += 1
                self.ranks[str(rank)] += 1
                self.counts[row['turn_type']] += 1
                if row.get('judge_result') is not None:
                    self.counts['judge_receipts'] += 1
                    self.counts[f'judge_replica_{rank % 2}_receipts'] += 1
                    if row['turn_type'] != 'answer':
                        self.error('A tool completion contains a judge receipt')
                if row.get('optimization_skipped'):
                    self.counts['masked_completions'] += 1
                try:
                    parts = paper_reward_components(row['response'], row, row['reward_parameters'])
                    if not math.isclose(row['reward'], parts['computed_reward'], rel_tol=1e-6, abs_tol=1e-6):
                        self.error(f'Reward mismatch at step {row["policy_step"]}, rank {rank}')
                    if not math.isfinite(row['reward']) or not math.isfinite(row['advantage']):
                        self.error(f'Nonfinite reward/advantage at rank {rank}')
                except Exception as exc:
                    self.error(f'Receipt/reward audit: {type(exc).__name__}: {exc}')
                self.groups[row['group_id']].append(row['reward'])
        for row in self.records(self.output / 'rollouts' / 'training-metrics.jsonl'):
            self.metrics = row
        for folder in self.output.glob('checkpoint-*'):
            if folder.name in self.checkpoints or not (folder / 'checkpoint_complete.json').is_file():
                continue
            valid = is_complete_checkpoint(folder)
            marker = json.loads((folder / 'checkpoint_complete.json').read_text())
            self.checkpoints[folder.name] = dict(complete=valid, step=marker['step'],
                world_size=marker['world_size'], zero_stage=marker.get('zero_stage'),
                bytes=sum(marker['files'].values()), files=len(marker['files']))
            if not valid:
                self.error(f'Checkpoint completion marker has inconsistent files: {folder.name}')
        processes = []
        for folder in Path('/proc').iterdir():
            if not folder.name.isdigit():
                continue
            try:
                command = (folder / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
                if any(name in command for name in ['bootstrap_handy_runtime.py', 'launch_handy_rl.py',
                                                     'rl_pod_worker.py', 'rl_judge_server.py']):
                    processes.append(dict(pid=int(folder.name), command=command))
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
        phase = 'starting'
        if any('bootstrap_handy_runtime.py' in p['command'] for p in processes):
            phase = 'restoring_runtime'
        elif any('rl_judge_server.py' in p['command'] for p in processes):
            phase = 'loading_judges'
        if any('rl_pod_worker.py' in p['command'] for p in processes):
            phase = 'loading_policy_or_data'
        if self.counts['completions']:
            phase = 'training'
        running = alive(self.launch['pid'])
        upload_path = self.output / 'hf-upload.json'
        upload = json.loads(upload_path.read_text()) if upload_path.is_file() else None
        if not running:
            phase = 'complete' if upload and upload.get('status') == 'complete' else 'stopped'
        complete_groups = [rows for rows in self.groups.values() if len(rows) == 8]
        result = dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), phase=phase,
            launcher_alive=running, launch=self.launch, counts=dict(self.counts), per_rank_completions=dict(self.ranks),
            complete_prompt_groups=len(complete_groups),
            groups_with_zero_reward_variance=sum(max(rows)-min(rows) < 1e-8 for rows in complete_groups),
            latest_training_metrics=self.metrics, checkpoints=self.checkpoints,
            errors=self.errors, processes=processes, huggingface_upload=upload,
            audit_method='CPU observation of actual completions, reward receipts and checkpoint files; no model queries')
        if self.manifest:
            args = self.manifest['arguments']
            result['run_configuration'] = dict(world_size=self.manifest['world_size'],
                zero_stage=self.manifest['deepspeed_config']['zero_optimization']['stage'],
                model=args['model_id'], grad_accum=args['grad_accum'], steps_per_generation=args['steps_per_generation'],
                num_generations=args['num_generations'], learning_rate=args['learning_rate'], beta=args['beta'],
                reward_design=args['reward_design'], freeze_vision_encoder=args['freeze_vision_encoder'])
        try:
            gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                           '--format=csv,noheader,nounits'], text=True, timeout=15)
            result['gpu_memory_mib_and_utilization'] = gpu.strip().splitlines()
        except (OSError, subprocess.SubprocessError) as exc:
            result['gpu_inventory_error'] = type(exc).__name__
        payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
        Path('/root/handy-training-audit.json').write_text(payload)
        (self.logs / 'audit-report.json').write_text(payload)
        print(json.dumps(dict(time=result['time'], phase=phase, counts=result['counts'],
                              checkpoints=list(self.checkpoints))), flush=True)
        return running


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', type=Path, default=Path('/root/handy-production-launch.json'))
    args = parser.parse_args()
    audit = Audit(json.loads(args.launch.read_text()))
    while True:
        try:
            if not audit.poll():
                break
        except Exception as exc:
            print(f'Audit observation delayed: {type(exc).__name__}: {exc}', flush=True)
        time.sleep(60)


if __name__ == '__main__':
    main()
