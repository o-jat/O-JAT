#!/usr/bin/env python3
"""Read-only source collection; creates a new transfer directory each invocation."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, shutil, subprocess, re
B=Path('/work/nvme/bgiv/ziyir2/handy-run')
C=B/'rl-4b2b-queue-20261116'
OUT=Path('/u/ziyir2/transfer')/('sft-rl-training-eval-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
OUT.mkdir()
entries=[]; excluded=[]
skip={'.git','__pycache__','.pytest_cache','.cache','build','dist','node_modules','logs','results','state','cache','backups','extensions','wandb'}
weights={'.pyc','.so','.o','.a','.safetensors','.pt','.pth','.bin','.ckpt','.mp4','.png','.jpg','.jpeg','.gif','.pdf','.ipynb','.sqlite3'}
def sha(b):return hashlib.sha256(b).hexdigest()
def cp(src, rel):
 src=Path(src); dst=OUT/rel
 before=src.stat(); data=src.read_bytes(); after=src.stat()
 if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('Source changed: '+str(src))
 original_hash=sha(data)
 data=re.sub(rb"(?m)^export OPENAI_API_KEY=['\"]sk-[A-Za-z0-9_-]{30,}['\"]$", b'export OPENAI_API_KEY="${OPENAI_API_KEY:-}"', data)
 dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(data);dst.chmod(before.st_mode & 0o777)
 entries.append(dict(source=str(src),path=str(rel),bytes=len(data),sha256=sha(data),original_source_sha256=original_hash,source_mtime_utc=datetime.fromtimestamp(before.st_mtime,timezone.utc).isoformat()))
def tree(src,rel):
 src=Path(src)
 for root,dirs,files in os.walk(src,followlinks=False):
  dirs[:]=sorted(d for d in dirs if d not in skip and not d.startswith('.venv') and not d.endswith('.egg-info'))
  for d in list(dirs):
   p=Path(root)/d
   if p.is_symlink():
    dirs.remove(d);excluded.append(dict(path=str(p),reason='directory symlink',target=str(p.readlink())))
  for n in sorted(files):
   p=Path(root)/n
   if p.suffix.lower() in weights or n in {'.env','.DS_Store'} or p.stat().st_size>25_000_000:
    continue
   if p.is_symlink():
    excluded.append(dict(path=str(p),reason='file symlink',target=str(p.readlink())));continue
   cp(p,Path(rel)/p.relative_to(src))
# Capture the deployed manifest before taking the source snapshot.
pins=(C/'source-sha256.json').read_bytes()
for rel in ['training-code','code','tool-repo','config','data']:
 tree(C/rel,Path('source/handy-run')/C.name/rel)
for p in sorted(C.iterdir()):
 if p.is_file() and (p.suffix=='.py' or p.name in {'deployment.json','source-sha256.json','external-sha256.json','selection-policy.json','allocation-selection.json','2b-source.json'}):cp(p,Path('source/handy-run')/C.name/p.name)
# Third party sources and all local build/runtime support (no compiled binaries).
tree(B/'ovad-evaluation/thirdparty','source/handy-run/ovad-evaluation/thirdparty')
for rel in ['partition-backup-20261112','partition-single-a100-20261113','ovad-evaluation','policy-evaluation','policy-evaluation-original','rl-4b','h200-reservations-20261117T224202Z']:
 p=B/rel
 for f in sorted(p.iterdir()):
  if f.is_file() and (f.suffix in {'.py','.sh','.sbatch'} or f.name.startswith('requirements')):cp(f,Path('source/handy-run')/rel/f.name)
for rel in ['env.sh','build-native-extensions.sh','merge-stage2-streaming.py','requirements-tools-extra.txt','policy-evaluation/config/graph-config.yaml','data/rl-resume70/train.jsonl']:
 cp(B/rel,Path('source/handy-run')/rel)
# Prior recipe files are needed by the preserved reward-equivalence CPU test.
for rel in ['gu_sft/rl_judge.py','gu_sft/rl_paper_rewards.py','gu_sft/rl_trainer.py','training/rl.py']:
 cp(B/'rl-4b/code'/rel,Path('source/handy-run/rl-4b/code')/rel)
# Exact selected model provenance, without model parameters or credentials.
for p in sorted((B/'models').glob('*source*.json')):cp(p,Path('provenance/models')/p.name)
for rel in ['models/Qwen3-VL-32B-stage2-SFT-merged/merge-provenance.json','rl-4b2b-queue-20261116/training/rl/final/gu_sft_config.json','rl-4b2b-queue-20261116/training/sft/final/gu_sft_config.json']:
 p=B/rel
 if p.exists():cp(p,Path('provenance')/rel)
cp(Path('/u/ziyir2/transfer/MODEL_SOURCES.json'),'provenance/models/legacy-MODEL_SOURCES.json')
cp(Path('/u/ziyir2/transfer/SETUP.txt'),'provenance/legacy-SETUP.txt')
# Package original model metadata listed by deployment, not tensor files.
for name in ['Qwen3-VL-2B-Instruct','Qwen3-VL-32B-Instruct','Qwen3-VL-32B-stage2-SFT-merged','handy-4b-full-rl-8c0e650b27f5','Handyvqa-Qwen-8B-RL']:
 p=B/'models'/name
 if p.exists():
  for f in p.iterdir():
   if f.is_file() and f.suffix in {'.json','.jinja','.txt','.md'}:cp(f,Path('provenance/model-metadata')/name/f.name)
# Capture installed versions using package metadata, without importing GPU libraries.
for name,rel in [('training','rl-4b/.venv'),('policy','ovad-evaluation/.venv-policy'),('tools','ovad-evaluation/.venv-tools')]:
 env=B/rel
 lines=[]
 for p in sorted(env.glob('lib/python*/site-packages/*.dist-info/METADATA')):
  fields={}
  for l in p.read_text(errors='replace').splitlines():
   if l.startswith('Name: '):fields['name']=l[6:]
   if l.startswith('Version: '):fields['version']=l[9:]
   if len(fields)==2:break
  if len(fields)==2:lines.append(fields['name']+'=='+fields['version'])
 (OUT/'provenance'/('installed-'+name+'.txt')).write_text('\n'.join(sorted(lines,key=str.lower))+'\n')
# Inventory external media with exact source/destination mapping, without copying videos.
media={}
for p in [C/'data/test.jsonl',B/'data/rl-resume70/train.jsonl']:
 for l in p.read_text().splitlines():
  row=json.loads(l);s=row['input'];kind='eval' if p.name=='test.jsonl' else 'train'
  media[s]=dict(source=s,destination='media/'+kind+'/'+Path(s).parent.name+'/'+Path(s).name)
(OUT/'provenance/media-files.json').write_text(json.dumps(list(media.values()),indent=2)+'\n')
# Verify only collected source pins, including uncommitted deployed fixes.
pinmap=json.loads(pins);matches=0;unpackaged=[]
for rel,h in pinmap.items():
 p=OUT/'source/handy-run'/C.name/rel
 if p.is_file():
  original=next(e['original_source_sha256'] for e in entries if e['path']==str(p.relative_to(OUT)))
  if original!=h:raise RuntimeError('Deployment pin mismatch: '+rel)
  matches+=1
 else:unpackaged.append(rel)
if (C/'source-sha256.json').read_bytes()!=pins:raise RuntimeError('Deployment changed during collection')
changed=[e['source'] for e in entries if sha(Path(e['source']).read_bytes())!=e['original_source_sha256']]
if changed:raise RuntimeError('Source changed during collection: '+str(changed))
(OUT/'provenance/source-files.json').write_text(json.dumps(entries,indent=2)+'\n')
(OUT/'provenance/excluded-links.json').write_text(json.dumps(excluded,indent=2)+'\n')
(OUT/'provenance/collection.json').write_text(json.dumps(dict(collected_utc=datetime.now(timezone.utc).isoformat(),source_root=str(B),campaign=C.name,deployed_manifest_sha256=sha(pins),matched_deployment_pins=matches,unpackaged_pins=unpackaged,source_files=len(entries),source_bytes=sum(x['bytes'] for x in entries),source_changed_during_collection=changed),indent=2)+'\n')
cp(Path(__file__),'provenance/collect_latest_sft_rl.py')
print(OUT,flush=True)
Path('/u/ziyir2/transfer/latest-sft-rl-bundle.txt').write_text(str(OUT)+'\n')
