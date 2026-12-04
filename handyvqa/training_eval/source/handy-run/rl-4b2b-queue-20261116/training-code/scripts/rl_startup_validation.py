"""Validate real optimizer updates before cancelling backup queue routes."""
from collections import Counter
import datetime
import hashlib
import json
import math
import os
from pathlib import Path

from gu_sft.rl_checkpoint import is_complete_checkpoint
from gu_sft.rl_logging import reward_components
from scripts.rl_queue_race import (race_path,validation_path,validated_route,
                                   publish_winner,cancel_active_jobs,release_pending_jobs)


def threshold(directory):
    path=race_path(directory)
    if not path.exists():
        return 0
    value=json.loads(path.read_text()).get('cancel_after_updates',0)
    if type(value) is not int or value<0:
        raise ValueError('Startup validation update count must be a nonnegative integer')
    return value


def check_startup(directory,step,config):
    directory=Path(directory)
    checkpoint=directory/f'checkpoint-{step}'
    if not is_complete_checkpoint(checkpoint):
        raise ValueError('Startup validation requires a complete resumable checkpoint')
    state=json.loads((checkpoint/'trainer_state.json').read_text())
    manifest_path=directory/'rl_run.json'
    manifest=json.loads(manifest_path.read_text())
    if manifest['arguments']['tool_sft_coef']!=0:
        raise ValueError('Startup validation expected pure GRPO without SFT loss')
    if manifest['world_size']!=config.get('validation_world_size',2):
        raise ValueError('Startup validation world size does not match the run')
    if (config.get('validation_expected_max_steps') is not None
            and state.get('max_steps')!=config['validation_expected_max_steps']):
        raise ValueError('Startup run does not have the expected full training schedule')
    logs=[row for row in state['log_history'] if 'loss' in row and 0<row.get('step',0)<=step]
    if len({row['step'] for row in logs})<config['cancel_after_updates']:
        return None
    for row in logs:
        if any('tool_sft' in key for key in row):
            raise ValueError('Unexpected SFT loss in startup validation')
        if any((isinstance(v,(int,float)) and not math.isfinite(v)) or
               (isinstance(v,str) and v.lower() in ('nan','inf','-inf','infinity','-infinity'))
               for v in row.values()):
            raise ValueError('Nonfinite training metric during startup validation')
        if not isinstance(row['loss'],(int,float)):
            raise ValueError('Training loss is not numeric')
        if row.get('grad_norm') is not None and (not isinstance(row['grad_norm'],(int,float))
                                                or not math.isfinite(row['grad_norm'])):
            raise ValueError('Nonfinite gradient norm during startup validation')
    if not any(row.get('grad_norm',0)>0 or row.get('reward_std',0)>0 for row in logs):
        return None
    groups=Counter();turns=Counter();ranks=set();judged=0
    for path in (directory/'rollouts').glob('completions-rank*.jsonl'):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row['policy_step']>=step:
                continue
            if not math.isfinite(row['reward']) or not math.isfinite(row['advantage']):
                raise ValueError('Nonfinite reward/advantage during startup validation')
            if row['reward_parameters'].get('judge_configuration')!=manifest['judge_configuration']:
                raise ValueError('Startup completion used a different judge from the run manifest')
            components=reward_components(row['response'],row,row['reward_parameters'])
            if not math.isclose(row['reward'],components['computed_reward'],abs_tol=1e-6,rel_tol=1e-6):
                raise ValueError('Startup reward does not match its saved components/judge receipt')
            if (isinstance(row.get('judge_result'),dict)
                    and row['judge_result'].get('status')=='unscorable'
                    and not row.get('optimization_skipped')):
                raise ValueError('Unscorable judge result was not excluded from optimization')
            if row.get('optimization_skipped'):
                if row['advantage']!=0:
                    raise ValueError('Excluded judge-failure group has a nonzero advantage')
                continue
            groups[row['group_id']]+=1;turns[row['turn_type']]+=1;ranks.add(row['rank'])
            if (row['turn_type']=='answer' and row.get('judge_result')
                    and row['judge_result'].get('status')!='unscorable'):
                judged+=1
    expected=config.get('validation_group_size',8)
    if any(size!=expected for size in groups.values()):
        raise ValueError('Incomplete completion group during startup validation')
    if (len(groups)<config.get('validation_min_groups',16) or not judged
            or len(ranks)!=config.get('validation_world_size',2)):
        return None
    return dict(completed_updates=step,checkpoint=checkpoint.name,groups=len(groups),
                scored_completions=sum(groups.values()),turn_counts=dict(turns),
                judged_answer_completions=judged,ranks=sorted(ranks),finite_metrics=True,
                rewards_and_judge_receipts_verified=True,
                run_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())


def confirm_startup(trainer):
    minimum=threshold(trainer.args.output_dir)
    if not minimum or trainer.state.global_step<minimum:
        return
    import torch
    result=[None]
    if trainer.is_world_process_zero():
        try:
            directory=Path(trainer.args.output_dir)
            path=race_path(directory);config=json.loads(path.read_text())
            winner=json.loads(path.with_suffix('.winner.json').read_text())
            job=os.environ.get('SLURM_JOB_ID','')
            if job not in config['routes'][winner['route']]:
                raise ValueError('Unregistered allocation tried to validate a queue route')
            if not validated_route(directory,config,winner):
                evidence=check_startup(directory,trainer.state.global_step,config)
                if evidence is None:
                    result[0]=dict(status='pending')
                else:
                    proof=dict(version=1,**winner,allocation_job_id=job,**evidence,
                               validated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
                    publish_winner(validation_path(directory),proof)
            if result[0] is None:
                losers=[j for route,jobs in config['routes'].items() if route!=winner['route'] for j in reversed(jobs)]
                cancel_active_jobs(losers)
                own=config['routes'][winner['route']]
                release_pending_jobs(own[own.index(job)+1:])
                result[0]=dict(status='validated')
                print(f"RL startup validated at optimizer step {trainer.state.global_step}; backup routes cancelled.",flush=True)
        except Exception as exc:
            result[0]=dict(status='error',error=f'{type(exc).__name__}: {exc}')
    if torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(result,src=0)
    if result[0]['status']=='error':
        raise RuntimeError(result[0]['error'])


def startup_callback(trainer):
    from transformers import TrainerCallback

    class StartupCheckpoint(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            minimum=threshold(args.output_dir)
            if minimum and state.global_step>=minimum and not validation_path(args.output_dir).exists():
                control.should_save=True
            return control
    return StartupCheckpoint()
