#!/usr/bin/env python3
"""Prepare one independent production evaluation plan; does not launch it."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--limit',type=int,help='Evaluate the first N validation questions; default: all 503')
p.add_argument('--root',type=Path,required=True)
p.add_argument('--model',type=Path,required=True)
p.add_argument('--label',required=True)
p.add_argument('--run',type=Path,required=True)
p.add_argument('--policy-gpu',required=True)
p.add_argument('--tool-gpus',required=True,help='Comma-separated CUDA tokens; disjoint from policy GPU')
a=p.parse_args();r=a.root.resolve();c=r/'rl-4b2b-queue-20261116';run=a.run.resolve()
if run.exists():p.error('Run directory must not exist; every evaluation needs a fresh directory')
if a.policy_gpu in a.tool_gpus.split(','):p.error('Policy and tool GPUs must be disjoint')
rows=[json.loads(x) for x in (c/'data/test_prompts.jsonl').read_text().splitlines()]
ids=[x['question_id'] for x in rows]
if len(ids)!=503 or len(set(ids))!=503:p.error('Expected exactly 503 unique question IDs')
if a.limit is not None:
 if not 1 <= a.limit <= len(ids):p.error('--limit must be between 1 and 503')
 ids=ids[:a.limit]
model=a.model.resolve()
if not (model/'config.json').is_file():p.error('Model directory lacks config.json; transfer weights first')
settings=dict(question_ids=ids,model=str(model),vision=hashlib.sha256((c/'config/vision.json').read_bytes()).hexdigest(),tools=hashlib.sha256((c/'config/tools-h200-rl.json').read_bytes()).hexdigest(),prompts=hashlib.sha256((c/'data/test_prompts.jsonl').read_bytes()).hexdigest(),worker=hashlib.sha256((c/'gpu_worker.py').read_bytes()).hexdigest())
identity=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
run.mkdir(parents=True);(run/'records').mkdir()
plan=dict(campaign_id='transferred-independent-evaluation',job='standalone',model_label=a.label,model=str(model),config_hash=identity,run_config=str(c/'config/vision.json'),dataset=str(c/'data'),tools_config=str(c/'config/tools-h200-rl.json'),batch_size=5,question_ids=ids,output=str(run/'output'),shared_records=str(run/'records'),policy_gpu=a.policy_gpu,tool_gpus=a.tool_gpus,stage_parallel=False,runtime_lane=0,transfer_settings=settings)
(run/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(run/'plan.json')
