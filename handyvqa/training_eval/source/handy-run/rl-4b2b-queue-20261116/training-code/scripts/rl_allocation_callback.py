"""Checkpoint at an optimizer boundary before a Slurm allocation expires."""
import json
import math
from pathlib import Path
import time

import torch
from transformers import TrainerCallback


class AllocationDeadline(TrainerCallback):
    def __init__(self, trainer, deadline, reserve=1800, clock=time.time):
        if not math.isfinite(deadline) or reserve <= 0:
            raise ValueError('A finite deadline and positive checkpoint reserve are required')
        self.trainer, self.deadline, self.reserve, self.clock = trainer, deadline, reserve, clock
        self.pause_requested = False
        self.step_started = None
        self.longest_step = self.longest_save = 0.

    def remaining(self):
        return self.deadline-self.clock()

    def save_duration(self, duration):
        self.longest_save = max(self.longest_save,duration)

    def on_train_begin(self, args, state, control, **kwargs):
        if self.remaining() <= self.reserve:
            raise RuntimeError('Allocation has insufficient time left to begin training safely')

    def on_step_begin(self, args, state, control, **kwargs):
        self.step_started = self.clock()

    def on_step_end(self, args, state, control, **kwargs):
        now = self.clock()
        if self.step_started is not None:
            self.longest_step = max(self.longest_step,now-self.step_started)
        # Leave time for a slow next update and a slow checkpoint. All ranks
        # participate in this decision and must enter the same save collectives.
        reserve = max(self.reserve,2*self.longest_step+2*self.longest_save+120)
        stop = state.global_step < state.max_steps and self.deadline-now <= reserve
        decision = torch.tensor(int(stop),device=self.trainer.accelerator.device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(decision,op=torch.distributed.ReduceOp.MAX)
        if decision.item():
            self.pause_requested = True
            control.should_save = True
            control.should_training_stop = True
        row = dict(step=state.global_step,remaining_seconds=self.deadline-now,
                   reserve_seconds=reserve,longest_update_seconds=self.longest_step,
                   longest_checkpoint_seconds=self.longest_save,pause_requested=self.pause_requested)
        if self.trainer.accelerator.device.type == 'cuda':
            device = self.trainer.accelerator.device
            row.update(peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
                       peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30,
                       total_gpu_gib=torch.cuda.get_device_properties(device).total_memory/2**30)
        folder = Path(args.output_dir)/'allocation-metrics'
        folder.mkdir(exist_ok=True)
        import os
        path = folder/f"{os.environ.get('SLURM_JOB_ID','local')}-rank{self.trainer.accelerator.process_index}.jsonl"
        with path.open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        return control
