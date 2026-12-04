"""Probe CUDA inside the actual Slurm task, then execute an unchanged entry point."""
import argparse
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import traceback

from gu_sft.rollout import atomic_json

ENV_FIELDS = ('SLURM_JOB_ID', 'SLURM_STEP_ID', 'SLURM_JOB_NODELIST', 'SLURM_JOB_GPUS',
              'SLURM_STEP_GPUS', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
              'NVIDIA_VISIBLE_DEVICES', 'PYTORCH_NVML_BASED_CUDA_CHECK')


def probe(path):
    result = dict(passed=False, hostname=socket.gethostname(), pid=os.getpid(),
                  environment={k: os.environ[k] for k in ENV_FIELDS if k in os.environ})
    atomic_json(path, result)
    try:
        result['nvidia_smi'] = []
        for args in (['nvidia-smi', '-L'], ['nvidia-smi',
                '--query-gpu=index,name,uuid,driver_version,memory.total,mig.mode.current', '--format=csv']):
            try:
                p = subprocess.run(args, capture_output=True, text=True, timeout=20)
                result['nvidia_smi'].append(dict(command=args, returncode=p.returncode,
                                                stdout=p.stdout, stderr=p.stderr))
            except (OSError, subprocess.TimeoutExpired) as exc:
                result['nvidia_smi'].append(dict(command=args, error=str(exc)))
        atomic_json(path, result)
        import torch
        result.update(torch_version=torch.__version__, torch_cuda_version=torch.version.cuda,
                      nvml_visible_device_count=torch.cuda.device_count())
        atomic_json(path, result)
        torch.cuda.init()
        if torch.cuda.device_count() != 1:
            raise ValueError('Direct baseline requires exactly one visible CUDA device')
        props = torch.cuda.get_device_properties(0)
        result['device'] = dict(name=props.name, memory_bytes=props.total_memory,
                                capability=[props.major, props.minor])
        # NVML visibility alone does not prove CUDA allocation/kernel execution.
        x = torch.ones((8, 8), dtype=torch.bfloat16, device='cuda:0')
        observed = (x @ x).sum().item()
        torch.cuda.synchronize()
        if observed != 512:
            raise ValueError('CUDA BF16 matrix operation returned an unexpected value')
        del x
        torch.cuda.empty_cache()
        result.update(passed=True, bf16_matmul_sum=observed)
    except BaseException as exc:
        result.update(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        atomic_json(path, result)
        raise
    atomic_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics', required=True)
    parser.add_argument('--module', required=True, choices=['gu_sft.direct_baseline'])
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    Path(args.diagnostics).parent.mkdir(parents=True, exist_ok=True)
    probe(args.diagnostics)
    remainder = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    sys.argv = [args.module] + remainder
    runpy.run_module(args.module, run_name='__main__')


if __name__ == '__main__':
    main()
