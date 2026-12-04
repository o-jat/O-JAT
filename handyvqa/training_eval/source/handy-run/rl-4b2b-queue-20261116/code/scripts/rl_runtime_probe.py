#!/usr/bin/env python3
"""Run the real RL entry point with per-rank GPU/resume diagnostics."""
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import TrainerCallback
from training import rl

RANK = int(os.environ.get('RANK', '0'))
PHASE = os.environ.get('GU_RL_PHASE', 'initial')
DESTINATION = Path(os.environ['GU_RL_AUDIT_DIR'])
DESTINATION.mkdir(parents=True, exist_ok=True)


def digest(tensor):
    return hashlib.sha256(tensor.detach().reshape(-1)[:256].float().cpu().numpy().tobytes()).hexdigest()


def model_sample(model):
    result = {}
    if model is not None:
        for name, parameter in model.named_parameters():
            if 'q_proj.weight' not in name:
                continue
            part = getattr(parameter, 'ds_tensor', parameter)
            if part.numel():
                result[name] = digest(part)
            if len(result) == 3:
                break
    return result


def optimizer_sample(optimizer):
    chain = []
    while optimizer is not None:
        chain.append(type(optimizer).__name__)
        child = getattr(optimizer, 'optimizer', None)
        if child is None or child is optimizer:
            break
        optimizer = child
    result = dict(chain=chain, states=[])
    for state in getattr(optimizer, 'state', {}).values():
        sample = {}
        for key, value in state.items():
            if torch.is_tensor(value):
                sample[key] = value.item() if value.numel() == 1 else digest(value)
            elif isinstance(value, (int, float, str)):
                sample[key] = value
        result['states'].append(sample)
        if len(result['states']) == 3:
            break
    return result


def record(event, **values):
    torch.cuda.synchronize()
    device = torch.cuda.current_device()
    data = dict(event=event, phase=PHASE, rank=RANK, time=time.time(),
                world_size=torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
                device=device, gpu=torch.cuda.get_device_name(device),
                allocated_gib=torch.cuda.memory_allocated()/2**30,
                reserved_gib=torch.cuda.memory_reserved()/2**30,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, **values)
    with (DESTINATION / f'{PHASE}-rank{RANK}.jsonl').open('a') as stream:
        stream.write(json.dumps(data)+'\n')
    print('RL_AUDIT '+json.dumps(data), flush=True)


class RuntimeCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def snapshot(self, event, state, **kwargs):
        trainer = self.trainer
        record(event, step=state.global_step,
               policy=model_sample(trainer.model), reference=model_sample(trainer.ref_model),
               optimizer=optimizer_sample(kwargs.get('optimizer')),
               scheduler=kwargs['lr_scheduler'].state_dict() if kwargs.get('lr_scheduler') else None,
               engine=type(trainer.model_wrapped).__name__,
               zero_stage=trainer.model_wrapped.zero_optimization_stage() if hasattr(trainer.model_wrapped,'zero_optimization_stage') else None)

    def on_train_begin(self, args, state, control, **kwargs):
        self.snapshot('train_begin',state,**kwargs)

    def on_step_end(self, args, state, control, **kwargs):
        self.snapshot('step_end',state,**kwargs)
        stop = int(os.environ.get('GU_RL_STOP_AFTER_STEP', '0'))
        if stop and state.global_step >= stop:
            control.should_save = True
            control.should_training_stop = True
        return control

    def on_save(self, args, state, control, **kwargs):
        record('checkpoint_saved', step=state.global_step)

    def on_train_end(self, args, state, control, **kwargs):
        self.snapshot('train_end', state, **kwargs)


class ProbeTrainer(rl.GRPOTrainer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.add_callback(RuntimeCallback(self))
        record('trainer_initialized', policy=model_sample(self.model), reference=model_sample(self.ref_model))

    def _generate_and_score_completions(self, inputs):
        result = super()._generate_and_score_completions(inputs)
        record('rollout', step=self.state.global_step,
               question_ids=[x['question_id'] for x in inputs],
               turns=[x['turn_type'] for x in inputs],
               frames=[len(x['images']) for x in inputs],
               prompt_tokens=result['prompt_mask'].sum(-1).tolist(),
               completion_tokens=result['completion_mask'].sum(-1).tolist(),
               advantages=result['advantages'].tolist())
        return result


if __name__ == '__main__':
    rl.GRPOTrainer = ProbeTrainer
    rl.main()
    record('process_finished')
    torch.distributed.barrier()
    if PHASE == 'resumed' and RANK == 0:
        subprocess.run([sys.executable, str(Path(__file__).with_name('check_rl_runtime_result.py')),
                        str(DESTINATION)], check=True)
