"""Configure only this isolated route for 40 GB A100 GPUs."""
from pathlib import Path
import ast
import hashlib
import json
import sys

D = Path(__file__).resolve().parent

def replace(path, before, after):
    text = path.read_text()
    assert text.count(before) == 1, (path, before)
    path.write_text(text.replace(before, after))

# Small policies use one GPU; the 32B policy uses three. The tool models
# always have three separate GPUs. Keep BF16 and all inference budgets.
replace(D/'policy/gu_sft/rollout.py',
    "max_memory={0: '40GiB', 1: '40GiB', 2: 0, 3: 0, 'cpu': 0}",
    "max_memory={**{i: ('32GiB' if i < int(os.environ['HANDY_POLICY_GPUS']) else 0) for i in range(torch.cuda.device_count())}, 'cpu': 0}")
replace(D/'policy/gu_sft/rollout.py',
    'Policy must fit entirely on its two allocated GPUs', 'Policy must fit entirely on its allocated GPUs')
replace(D/'policy/gu_sft/rollout.py',
    "elif len(visible) != 4 or args.tool_gpu.split(',') != visible[2:] or index != 0:",
    "elif len(visible) != int(os.environ['HANDY_POLICY_GPUS']) + 3 or args.tool_gpu.split(',') != visible[int(os.environ['HANDY_POLICY_GPUS']):] or index != 0:")
for folder in ['tools', 'tools-original']:
    replace(D/folder/'qwen_manager.py',
        'max_memory={0: "40GiB", 1: "40GiB", "cpu": 0}',
        'max_memory={0: "32GiB", 1: "32GiB", 2: "32GiB", "cpu": 0}')
replace(D/'ovad/gu_sft/ovad_server.py', 'torch.cuda.device_count() != 2', 'torch.cuda.device_count() != 3')
replace(D/'ovad/gu_sft/ovad_server.py', 'Expose exactly two allocated VLM GPUs', 'Expose exactly three allocated VLM GPUs')
replace(D/'ovad/gu_sft/ovad_server.py',
    "max_memory={0: '40GiB', 1: '40GiB', 'cpu': 0}",
    "max_memory={0: '32GiB', 1: '32GiB', 2: '32GiB', 'cpu': 0}")
replace(D/'worker.py', "','.join(gpus[2:])", "','.join(gpus[int(os.environ['HANDY_POLICY_GPUS']):])")
replace(D/'worker.py', "','.join(gpus[:2])", "','.join(gpus[:3])")
replace(D/'worker.py', 'CUDA_VISIBLE_DEVICES=gpus[2], OVAD_TRACKING_GPU=gpus[2]',
    'CUDA_VISIBLE_DEVICES=gpus[3], OVAD_TRACKING_GPU=gpus[3]')
replace(D/'worker.py', "expected = 3 if a.label == 'ovad' else 4",
    "expected = 6 if a.label == '32b-original' else 4\n    os.environ['HANDY_POLICY_GPUS'] = '3' if a.label == '32b-original' else '1'")

# Freeze the new OVAD code identity in its own plan only.
instrumentation = {str(p.relative_to(D/'ovad')): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (D/'ovad/gu_sft').glob('*.py')}
(D/'ovad/latency-code-sha256.json').write_text(json.dumps(instrumentation, indent=2)+'\n')
sys.path.insert(0, str(D/'ovad'))
from gu_sft.ovad_blind import code_files
path = D/'single-jobs-20261113/results/ovad/plan.json'
plan = json.loads(path.read_text())
plan['code_sha256'] = code_files(plan['source'])
path.write_text(json.dumps(plan, indent=2)+'\n')

for p in [D/'worker.py', D/'single-jobs-20261113/run-single.py', D/'policy/gu_sft/rollout.py',
          D/'ovad/gu_sft/ovad_server.py', D/'tools/qwen_manager.py', D/'tools-original/qwen_manager.py']:
    ast.parse(p.read_text(), filename=str(p))
print('A100 layout: small policies 1+3 GPUs; 32B policy 3+3 GPUs; OVAD 3+1 GPUs. BF16 retained.')
