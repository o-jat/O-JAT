#!/usr/bin/env python3
"""Read-only CPU checkpoint/update audit; no model loading, inference or Slurm mutations."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gu_sft.rl_checkpoint import is_complete_checkpoint


def weight_samples(folder):
    """Sample beginning/middle/end bytes of every exported tensor, without loading it."""
    folder=Path(folder);index=folder/'model.safetensors.index.json'
    files=sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else ['model.safetensors']
    result={}
    for name in files:
        with (folder/name).open('rb') as stream:
            size=struct.unpack('<Q',stream.read(8))[0];header=json.loads(stream.read(size));base=8+size
            for key,metadata in header.items():
                if key=='__metadata__':continue
                start,end=metadata['data_offsets'];length=end-start;width=min(128,length)
                offsets=sorted({0,max(0,(length-width)//2),max(0,length-width)})
                samples=[]
                for offset in offsets:
                    stream.seek(base+start+offset);samples.append(stream.read(width).hex())
                result[key]=dict(dtype=metadata['dtype'],shape=metadata['shape'],samples=samples)
    if not result:raise ValueError('No exported model tensors')
    return result


def optimizer_samples(path):
    # Import Torch only when a real checkpoint exists. mmap avoids loading
    # multi-gigabyte model/momentum/master tensors into login-node RAM.
    import torch
    saved=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    zero=saved.get('optimizer_state_dict',saved)
    masters=zero['single_partition_of_fp32_groups']
    base=zero['base_optimizer_state']
    states=list(base['state'].values()) if isinstance(base,dict) else base
    if not masters or not states:raise ValueError('Missing FP32 masters or Adam state')
    def sample(tensor):
        flat=tensor.detach().view(-1)
        ids=torch.linspace(0,flat.numel()-1,min(1024,flat.numel())).long()
        value=flat[ids].float()
        if not torch.isfinite(value).all():raise ValueError('Nonfinite sampled optimizer tensor')
        return value
    groups=[];probes=[]
    for master in masters:
        if master.dtype!=torch.float32:raise ValueError('Optimizer master weights are not FP32')
        values=sample(master);probes.append(values.tolist())
        groups.append(dict(dtype=str(master.dtype),elements=master.numel(),sampled_elements=len(values)))
    steps=[];momentum_nonzero=0
    for state in states:
        step=state['step'];step=int(step.item()) if hasattr(step,'item') else int(step)
        steps.append(step)
        for key in ('exp_avg','exp_avg_sq'):
            value=sample(state[key]);momentum_nonzero+=int(torch.count_nonzero(value))
    return dict(groups=groups,optimizer_steps=steps,sampled_nonzero_momentum_values=momentum_nonzero),probes


class GradientAudit:
    def __init__(self,run,initial):
        self.run=Path(run);self.initial=Path(initial)
        self.initial_samples=None;self.checked={};self.previous_masters={}

    def checkpoint(self,folder):
        step=int(folder.name.split('-')[-1])
        marker=json.loads((folder/'checkpoint_complete.json').read_text())
        if marker.get('zero_stage')!=2:raise ValueError('Expected ZeRO-2 checkpoint')
        if self.initial_samples is None:self.initial_samples=weight_samples(self.initial)
        actual=weight_samples(folder)
        if set(actual)!=set(self.initial_samples):raise ValueError('Checkpoint and SFT tensor names differ')
        counts={name:dict(sampled_tensors=0,changed_tensors=0) for name in ('vision','language')}
        for name,value in actual.items():
            group='vision' if 'visual' in name.split('.') else 'language'
            counts[group]['sampled_tensors']+=1
            counts[group]['changed_tensors']+=value!=self.initial_samples[name]
        tag=(folder/'latest').read_text().strip()
        optimizer_files=sorted((folder/tag).glob('*optim_states.pt'))
        if len(optimizer_files)!=marker['world_size']:raise ValueError('Incomplete optimizer partitions')
        states=[]
        for path in optimizer_files:
            summary,probes=optimizer_samples(path)
            if any(n!=step for n in summary['optimizer_steps']):
                raise ValueError('Adam step differs from checkpoint step')
            previous=self.previous_masters.get(path.name)
            if previous is not None:
                summary['changed_master_sample_values']=sum(a!=b for group,old in zip(probes,previous)
                    for a,b in zip(group,old))
            self.previous_masters[path.name]=probes
            states.append(dict(file=path.name,**summary))
        return dict(step=step,weight_changes_from_sft=counts,optimizer=states,
            sampling_note='Sampled weights/moments only. Unchanged BF16 samples do not establish absent FP32 updates.')

    def poll(self):
        now=datetime.datetime.now(datetime.timezone.utc).isoformat()
        report=dict(updated_at=now,read_only=True,gpu_used=False,scheduler_mutations=False,
                    run=str(self.run),status='waiting_for_training',checkpoints=self.checked,errors=[])
        manifest=self.run/'rl_run.json'
        if manifest.exists():
            run=json.loads(manifest.read_text());args=run['arguments']
            report.update(status='waiting_for_complete_checkpoint',configuration=dict(
                freeze_vision_encoder=args['freeze_vision_encoder'],learning_rate=args['learning_rate'],
                gradient_accumulation_steps=args['grad_accum'],world_size=run['world_size'],
                zero_stage=run['deepspeed_config']['zero_optimization']['stage']))
        for folder in sorted(self.run.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1])):
            if folder.name in self.checked or not is_complete_checkpoint(folder):continue
            try:
                self.checked[folder.name]=self.checkpoint(folder)
            except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
                report['errors'].append(dict(checkpoint=folder.name,error=f'{type(exc).__name__}: {exc}'))
        if self.checked:report['status']='checkpoint_updates_inspected'
        report['needs_attention']=bool(report['errors'])
        report['optimizer_steps_verified']=bool(self.checked) and not report['errors']
        for group in ('vision','language'):
            report[f'sampled_{group}_update_observed']=any(c['weight_changes_from_sft'][group]['changed_tensors']>0 for c in self.checked.values())
        report['actual_gpu_update_verified']=(report['optimizer_steps_verified'] and
            report['sampled_vision_update_observed'] and report['sampled_language_update_observed'])
        return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--initial-model',required=True)
    p.add_argument('--report',required=True);p.add_argument('--watch',action='store_true');p.add_argument('--interval',type=float,default=60)
    args=p.parse_args();audit=GradientAudit(args.run,args.initial_model);target=Path(args.report)
    while True:
        try:report=audit.poll()
        except Exception as exc:
            report=dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                status='audit_read_failed',error=f'{type(exc).__name__}: {exc}',read_only=True,gpu_used=False,needs_attention=True)
        temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2)+'\n');os.replace(temporary,target)
        if not args.watch:break
        time.sleep(max(1,args.interval))


if __name__=='__main__':main()
