"""Checkpoint production training at optimizer boundaries before a Slurm slice ends.

The deadline is allocation metadata, never a learning-rate or epoch limit. A
small CPU Gloo broadcast makes every rank take the same checkpoint/stop branch;
no test inference, reward calls, or extra CUDA synchronization is performed.
"""
import json
import math
import os
from pathlib import Path
import time


def stop_before_next_step(now, deadline, step_seconds):
    return now + max(0.0, step_seconds) >= deadline


def progress_record(state):
    completed = int(state.global_step) >= int(state.max_steps) > 0
    return dict(global_step=int(state.global_step), max_steps=int(state.max_steps),
                complete=completed, observed_unix=time.time())


def write_progress(output, state, accelerator):
    """All ranks finish saving before rank zero publishes training progress."""
    accelerator.wait_for_everyone()
    value = progress_record(state)
    if accelerator.is_main_process:
        target = Path(output) / 'training-progress.json'
        temporary = target.with_suffix('.tmp')
        with temporary.open('w') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    accelerator.wait_for_everyone()
    return value


def make_callback():
    """Create only within the real trainer; CPU tests use the pure helpers."""
    from transformers import TrainerCallback

    class AllocationCheckpoint(TrainerCallback):
        def __init__(self):
            self.deadline = float(os.environ.get('HANDY_TRAIN_SOFT_DEADLINE_UNIX', 'inf'))
            if not math.isfinite(self.deadline):
                self.deadline = None
            self.group = None
            self.step_started = None
            self.longest_step = 0.0

        def on_train_begin(self, args, state, control, **kwargs):
            # TrainerState is restored after interval configuration on resume.
            # Honor the requested save interval without modifying old checkpoints.
            state.save_steps = (math.ceil(state.max_steps * args.save_steps)
                                if 0 < args.save_steps < 1 else args.save_steps)
            if self.deadline is not None:
                import torch.distributed as dist
                if dist.is_available() and dist.is_initialized():
                    self.group = dist.new_group(backend='gloo')
            self.step_started = time.time()
            return control

        def on_step_begin(self, args, state, control, **kwargs):
            self.step_started = time.time()
            return control

        def on_step_end(self, args, state, control, **kwargs):
            now = time.time()
            if self.step_started is not None:
                self.longest_step = max(self.longest_step, now-self.step_started)
            stop = self.deadline is not None and stop_before_next_step(now, self.deadline, self.longest_step)
            if self.group is not None:
                import torch
                import torch.distributed as dist
                flag = torch.tensor([int(stop) if dist.get_rank() == 0 else 0], dtype=torch.int32, device='cpu')
                dist.broadcast(flag, src=0, group=self.group)
                stop = bool(flag.item())
            final_step = int(state.global_step) >= int(state.max_steps)
            if stop or final_step:
                control.should_save = True
            if stop and not final_step:
                control.should_training_stop = True
            return control

    return AllocationCheckpoint()
