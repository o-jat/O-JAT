#!/usr/bin/env python3
"""Create a relocated working copy. CPU only; no downloads, GPU work or job submission."""
import argparse, hashlib, json, shutil
from pathlib import Path
BUNDLE=Path(__file__).resolve().parents[1]
CAMPAIGN='rl-4b2b-queue-20261116'
OLD='/work/nvme/bgiv/ziyir2/handy-run'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--destination',type=Path,required=True)
 a=p.parse_args();r=a.destination.expanduser().resolve()
 if r.exists():p.error('Destination must not exist; choose a new directory')
 if BUNDLE==r or BUNDLE in r.parents:p.error('Keep working copies outside the immutable bundle')
 shutil.copytree(BUNDLE/'source/handy-run',r)
 c=r/CAMPAIGN
 replacements={OLD:str(r),'/scratch/ziyir2/GU_SFT/models':str(r/'models')}
 for x in json.loads((BUNDLE/'provenance/media-files.json').read_text()):replacements[x['source']]=str(r/x['destination'])
 replacements=sorted(replacements.items(),key=lambda x:-len(x[0]))
 modified=[]
 for f in r.rglob('*'):
  if not f.is_file():continue
  try:s=f.read_text()
  except UnicodeDecodeError:continue
  original=s
  for old,new in replacements:s=s.replace(old,new)
  if s!=original:f.write_text(s);modified.append(str(f.relative_to(r)))
 # Normalize legacy checkpoint tool names in copied prompts/trajectories only.
 # Raw question/option metadata, labels, hashes and source annotations stay intact.
 import sys
 sys.path.insert(0, str(c/'training-code'))
 from gu_sft.checkpoint_compat import normalize_trajectory_text
 for f in r.rglob('*.jsonl'):
  rows=[];changed=False
  for line in f.read_text().splitlines():
   if not line.strip():continue
   row=json.loads(line)
   for key in ('system','history','output'):
    if key not in row:continue
    value=json.dumps(row[key],ensure_ascii=False)
    normalized=normalize_trajectory_text(value)
    if normalized!=value:row[key]=json.loads(normalized);changed=True
   rows.append(row)
  if changed:
   f.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
   modified.append(str(f.relative_to(r)))
 # Recreate only required internal links, always within the relocated tree.
 links={'policy-evaluation/thirdparty':'../ovad-evaluation/thirdparty',
        'partition-backup-20261112/thirdparty':'../ovad-evaluation/thirdparty',
        'partition-single-a100-20261113/thirdparty':'../ovad-evaluation/thirdparty',
        'ovad-evaluation/thirdparty/detectron2/detectron2/model_zoo/configs':'../../configs',
        CAMPAIGN+'/tool-repo/thirdparty':'../../ovad-evaluation/thirdparty',
        CAMPAIGN+'/code/TubeletGraph/thirdparty':'../../../ovad-evaluation/thirdparty',
        CAMPAIGN+'/training-code/TubeletGraph/thirdparty':'../../../ovad-evaluation/thirdparty'}
 for rel,target in links.items():
  q=r/rel;q.parent.mkdir(parents=True,exist_ok=True)
  if not q.exists():q.symlink_to(target,target_is_directory=True)
 prep=c/'data/preparation.json';v=json.loads(prep.read_text())
 v['output_sha256']={n:digest(c/'data'/n) for n in v['output_sha256']};write(prep,v)
 # The preserved recipe's standalone CLI expects its training package at ROOT/code.
 runner=r/'standalone-rl';runner.mkdir();(runner/'code').symlink_to('../'+CAMPAIGN+'/training-code',target_is_directory=True)
 shutil.copy2(c/'training_recipe.py',runner/'orchestrator_rl.py')
 write(runner/'config.json',dict(sft_model=str(c/'training/sft/final'),judge_model=str(r/'models/Qwen3-VL-32B-Instruct'),train_jsonl=str(r/'data/rl-resume70/train.jsonl'),output_dir=str(c/'training/rl'),frame_cache=str(r/'cache/rl-frames'),judge_cache=str(r/'cache/rl-judge.sqlite3'),policy_gpus=['0','1'],judge_gpu='2',resume=False))
 for rel in ['models','cache','media/train','media/eval',CAMPAIGN+'/training',CAMPAIGN+'/results']:(r/rel).mkdir(parents=True,exist_ok=True)
 # Active deployment and hashes are historical references. The independent commands below
 # do not invoke the old scheduler or reuse its jobs, records, PIDs or lock state.
 write(r/'transfer-relocation.json',dict(bundle=str(BUNDLE),root=str(r),modified_files=modified,links=links,original_source_manifest=str(BUNDLE/'provenance/source-files.json'),scheduler_redeployment_required=True))
 print(r)
if __name__=='__main__':main()
