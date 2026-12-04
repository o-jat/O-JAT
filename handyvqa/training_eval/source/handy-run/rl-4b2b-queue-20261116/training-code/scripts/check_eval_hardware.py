"""Verify actual allocated GPU architecture and memory before loading eval models."""
import argparse
import json
import os

from gu_sft.rollout import atomic_json


def validate_devices(devices, shared_smoke=False):
    expected = 1 if shared_smoke else 2
    if len(devices) != expected:
        raise ValueError(f'Evaluation needs exactly {expected} GPU(s)')
    for i, device in enumerate(devices):
        if device['capability'] != [9, 0]:
            raise ValueError('Tool CUDA extensions require SM 9.0 (H100/H200); A100 kernels are not built')
        required_gib = 120 if shared_smoke else (24 if i == 0 else 75)
        if device['memory_bytes'] < required_gib * 1024**3:
            raise ValueError(f'GPU {i} has insufficient memory; requires at least {required_gib} GiB')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--shared-smoke', action='store_true', help='One H200 holds policy and tool weights')
    args = p.parse_args()
    import torch
    devices = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        devices.append(dict(index=i, name=props.name, memory_bytes=props.total_memory,
                            capability=[props.major, props.minor]))
    validate_devices(devices, shared_smoke=args.shared_smoke)
    result = dict(passed=True, devices=devices, torch=torch.__version__,
                  host_memory_mib=os.environ.get('SLURM_MEM_PER_NODE'),
                  partition=os.environ.get('SLURM_JOB_PARTITION'))
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
