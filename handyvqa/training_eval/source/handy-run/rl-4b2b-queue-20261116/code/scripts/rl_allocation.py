#!/usr/bin/env python3
"""Run the unchanged RL objective with an allocation deadline callback."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gu_sft.rl_checkpoint import is_complete_checkpoint
from scripts.rl_allocation_callback import AllocationDeadline
from scripts.rl_startup_validation import confirm_startup,startup_callback
from torch.distributed.elastic.multiprocessing.errors import record


class AllocationPaused(Exception):
    """Normal checkpointed pause; caught before the training entry point exports final weights."""


def allocation_trainer(base, deadline, reserve=1800, clock=time.time):
    class AllocationTrainer(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.allocation_deadline = AllocationDeadline(self,deadline,reserve,clock)
            self.add_callback(self.allocation_deadline)
            self.add_callback(startup_callback(self))

        def _save_checkpoint(self,*args,**kwargs):
            start = clock()
            super()._save_checkpoint(*args,**kwargs)
            self.allocation_deadline.save_duration(clock()-start)
            confirm_startup(self)

        def train(self,*args,**kwargs):
            result = super().train(*args,**kwargs)
            if self.allocation_deadline.pause_requested:
                checkpoint = Path(self.args.output_dir)/f'checkpoint-{self.state.global_step}'
                if not is_complete_checkpoint(checkpoint):
                    raise RuntimeError('Deadline pause did not publish the latest optimizer checkpoint')
                self.accelerator.wait_for_everyone()
                if self.is_world_process_zero():
                    job = os.environ.get('SLURM_JOB_ID','local')
                    path = Path(self.args.output_dir)/f'allocation-paused-{job}.json'
                    record = dict(job_id=job,step=self.state.global_step,checkpoint=checkpoint.name,
                                  max_steps=self.state.max_steps,deadline=deadline,saved_at=clock(),
                                  world_size=self.args.world_size)
                    temporary = path.with_suffix('.tmp')
                    with temporary.open('w') as stream:
                        json.dump(record,stream,indent=2)
                        stream.write('\n')
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary,path)
                self.accelerator.wait_for_everyone()
                raise AllocationPaused(f'Saved optimizer step {self.state.global_step}; resume in the next allocation')
            return result
    return AllocationTrainer


def slurm_deadline():
    value = os.environ.get('SLURM_JOB_END_TIME')
    if value and value.isdigit():
        return float(value)
    job = os.environ.get('SLURM_JOB_ID','')
    if not job.isdigit():
        raise ValueError('An allocation deadline requires a Slurm job')
    state = subprocess.run(['scontrol','show','job',job,'-o'],check=True,text=True,
                           capture_output=True,timeout=15).stdout
    end = next(part.split('=',1)[1] for part in state.split() if part.startswith('EndTime='))
    return datetime.datetime.fromisoformat(end).timestamp()


@record
def main():
    from training import rl
    rl.GRPOTrainer = allocation_trainer(rl.GRPOTrainer,slurm_deadline())
    try:
        # Catch a normal pause inside the error-recording boundary. Calling
        # the already-decorated main would falsely publish an elastic error
        # before our handler could intercept AllocationPaused.
        rl.main.__wrapped__()
    except AllocationPaused as exc:
        print(f'RL_ALLOCATION_PAUSED: {exc}',flush=True)
        # All ranks have saved and published the complete checkpoint before
        # leaving. A normal exit lets the failfast supervisor release the chain.
        import torch
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
