#!/usr/bin/env python3
"""Merge the supplied plain linear LoRA adapter, one shard at a time on CPU."""
import argparse,gc,hashlib,json,os,shutil,time,tempfile,struct
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
R=Path(__file__).resolve().parent
B=R/'models/Qwen3-VL-32B-Instruct'
A=Path('/work/nvme/bgiv/qilong/train_ckpt/QiLong26__Qwen3-VL-32B-stage2-SFT/adapter_final')
O=R/'models/Qwen3-VL-32B-stage2-SFT-merged'
T=O.with_name(O.name+'.merging')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--resume",action="store_true");args=parser.parse_args()
 torch.set_num_threads(2)
 cfg=json.loads((A/'adapter_config.json').read_text())
 assert cfg['peft_type']=='LORA' and cfg['bias']=='none'
 assert not any(cfg.get(k) for k in ('use_dora','use_rslora','fan_in_fan_out','rank_pattern','alpha_pattern','modules_to_save','layer_replication','lora_bias','use_qalora','target_parameters'))
 index=json.loads((B/'model.safetensors.index.json').read_text()); shards=sorted(set(index['weight_map'].values()))
 assert all((B/s).is_file() for s in shards),'Base download incomplete'
 assert not O.exists(),'Completed output already exists'
 assert not T.exists() or args.resume,'Staging exists; inspect it and use --resume'
 weights=load_file(str(A/'adapter_model.safetensors'),device='cpu')
 pairs={}
 for k in weights:
  assert k.startswith('base_model.model.')
  if k.endswith('.lora_A.weight'):
   bk=k[len('base_model.model.'):].replace('.lora_A.weight','.weight')
   bkey=k.replace('.lora_A.weight','.lora_B.weight')
   assert bk in index['weight_map'] and bkey in weights
   pairs[bk]=(k,bkey)
 assert len(pairs)*2==len(weights)
 T.mkdir(exist_ok=args.resume); used=set(); report=[]
 for shard in shards:
  existing=T/shard
  if existing.exists():
   with existing.open('rb') as f:
    n=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(n))
   expected={k for k,v in index['weight_map'].items() if v==shard}
   assert set(header)-{'__metadata__'}==expected
   assert existing.stat().st_size==8+n+max(v['data_offsets'][1] for k,v in header.items() if k!='__metadata__')
   used.update(k for k in pairs if index['weight_map'][k]==shard)
   report.append(dict(shard=shard,sha256=sha(existing)))
   print('Retained completed shard',shard,flush=True)
   continue
  print('Merging',shard,flush=True); state=load_file(str(B/shard),device='cpu')
  for key in state:
   if key not in pairs:continue
   ak,bk=pairs[key]; a,b=weights[ak],weights[bk]; w=state[key]
   assert a.dtype==b.dtype==torch.float32 and w.dtype==torch.bfloat16
   assert a.shape[0]==b.shape[1]==cfg['r'] and w.shape==(b.shape[0],a.shape[1])
   delta=(b@a)*(cfg['lora_alpha']/cfg['r'])
   merged=w+delta.to(w.dtype)
   assert torch.isfinite(merged).all(),key
   state[key]=merged;used.add(key)
   del delta,merged
  with tempfile.TemporaryDirectory(prefix='handy-stage2-',dir='/tmp') as temp:
   local=Path(temp)/shard
   save_file(state,str(local),metadata={'format':'pt'})
   temporary=(T/shard).with_suffix('.copying')
   with local.open('rb') as src,temporary.open('wb') as dest:
    shutil.copyfileobj(src,dest,length=8*1024*1024)
    dest.flush();os.fsync(dest.fileno())
   assert local.stat().st_size==temporary.stat().st_size
   temporary.rename(T/shard)
  report.append(dict(shard=shard,sha256=sha(T/shard)))
  del state;gc.collect()
 assert used==set(pairs)
 for p in B.iterdir():
  if p.is_file() and not p.name.endswith('.safetensors'):shutil.copy2(p,T/p.name)
 provenance=dict(base_revision='0cfaf48183f594c314753d30a4c4974bc75f3ccb',adapter=str(A),adapter_sha256=sha(A/'adapter_model.safetensors'),merged_linear_layers=len(used),formula='base_bf16 + ((B_float32 @ A_float32) * alpha/r).to(bfloat16)',shards=report)
 (T/'merge-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 T.rename(O);print('Merged model complete:',O,flush=True)
if __name__=='__main__':main()
