"""Prepare isolated A40 jobs; never edit or control the existing campaign."""
import hashlib
import json
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
R = D.parent

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')

def replace(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))

# Full precision model parallelism. GPUs 0/1 host the policy, 2/3 the tools.
rollout = D/'policy/gu_sft/rollout.py'
replace(rollout, 'device_map=device)', '''device_map='balanced',
            max_memory={0: '40GiB', 1: '40GiB', 2: 0, 3: 0, 'cpu': 0})
        if any(str(v) in ('cpu', 'disk') for v in self.model.hf_device_map.values()):
            raise RuntimeError('Policy must fit entirely on its two allocated GPUs')''')
replace(rollout, "elif args.tool_gpu == policy_gpu or (visible != [''] and args.tool_gpu not in visible):", "elif len(visible) != 4 or args.tool_gpu.split(',') != visible[2:] or index != 0:")
replace(D/'policy/gu_sft/tool_backend.py', "QWEN_DEVICE_MAP='cuda:0'", "QWEN_DEVICE_MAP='balanced'")
for folder in ('tools', 'tools-original'):
    replace(D/folder/'qwen_manager.py', 'device_map=os.environ.get("QWEN_DEVICE_MAP", "auto")',
            'device_map="balanced", max_memory={0: "40GiB", 1: "40GiB", "cpu": 0}')

# Native OVAD uses two VLM GPUs and a separate tracking GPU.
replace(D/'ovad/gu_sft/ovad_server.py', 'torch.cuda.device_count() != 1', 'torch.cuda.device_count() != 2')
replace(D/'ovad/gu_sft/ovad_server.py', 'Expose exactly the allocated VLM GPU', 'Expose exactly two allocated VLM GPUs')
replace(D/'ovad/gu_sft/ovad_server.py', "device_map='cuda:0', attn_implementation='sdpa'", "device_map='balanced', max_memory={0: '40GiB', 1: '40GiB', 'cpu': 0}, attn_implementation='sdpa'")

sys.path.insert(0, str(R/'nonarray-evaluation'))
from remaining import Remaining
rows = [json.loads(line) for line in (R/'data/policy-validation/test_prompts.jsonl').read_text().splitlines()]
campaigns = {}
sources = {
    '8b': R/'policy-evaluation/config/evaluation-8b-rl.json',
    '4b-rl': R/'policy-evaluation/config/evaluation-4b-rl.json',
    '32b-original': R/'policy-evaluation-original/config/evaluation.json',
    '4b-original': R/'nonarray-evaluation/config/4b-original.json',
}
for label, source in sources.items():
    cfg = json.loads(source.read_text())
    source_output = cfg['output']
    selected = rows
    spec_path = None
    if label in ('8b', '4b-original'):
        single = json.loads((R/f'nonarray-evaluation/config/{label}.json').read_text())
        spec_path = single['remaining_spec']
        remaining = Remaining(spec_path)
        selected = [row for row in remaining.spec['rows'] if remaining.own(row) is None and remaining.external(row) is None]
    tools = json.loads(Path(cfg['tools_config']).read_text())
    tools['repo'] = str(D/('tools-original' if 'original' in label else 'tools'))
    tools['thirdparty_root'] = str(D/'thirdparty')
    tools['python'] = str(D/'tools-python.sh')
    tools['state_change_cache_dir'] = str(D/'results'/label/'state-change-cache')
    save(D/f'config/{label}-tools.json', tools)
    cfg['tools_config'] = str(D/f'config/{label}-tools.json')
    cfg['output'] = str(D/'results'/label)
    for key in ('shard_plan', 'shard_plan_sha256', 'question_ids', 'remaining_spec', 'code_root'):
        cfg.pop(key, None)
    # Three questions x 30 min plus 30 min startup/cleanup, instead of 48h.
    batches = [[row['question_id'] for row in selected[i:i+3]] for i in range(0, len(selected), 3)]
    cfg.update(source_output=source_output, source_config=str(source), source_remaining_spec=spec_path,
               batches=batches)
    save(D/f'config/{label}.json', cfg)
    campaigns[label] = dict(kind='policy', tasks=len(batches), questions=len(selected), gpus=4)

original = json.loads((R/'runs/ovad-validation/plan.json').read_text())
ovad = dict(original, root=str(D/'results/ovad'), thirdparty=str(D/'thirdparty'), worker_python=str(D/'tools-python.sh'))
ovad['shards'] = [batch[i:i+3] for batch in original['shards'] for i in range(0, len(batch), 3)]
instrumentation = {str(p.relative_to(D/'ovad')): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (D/'ovad/gu_sft').glob('*.py')}
save(D/'ovad/latency-code-sha256.json', instrumentation)
sys.path.insert(0, str(D/'ovad'))
from gu_sft.ovad_blind import code_files, verify_plan
ovad['code_sha256'] = code_files(ovad['source'])
save(D/'results/ovad/plan.json', ovad)
verify_plan(ovad)
save(D/'config/ovad.json', dict(source_root=str(R/'runs/ovad-validation'), output=ovad['root'],
    source_remaining_spec=json.loads((R/'nonarray-evaluation/config/ovad.json').read_text())['remaining_spec']))
campaigns['ovad'] = dict(kind='ovad', tasks=len(ovad['shards']), questions=sum(map(len, ovad['shards'])), gpus=3)
save(D/'campaigns.json', campaigns)
print(json.dumps(campaigns, indent=2))
