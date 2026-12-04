"""Reuse matching completed predictions without rerunning inference at barriers."""
import hashlib
import json
import os
from pathlib import Path

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');os.replace(tmp,path)

class Remaining:
    def __init__(self,path): self.spec=json.loads(Path(path).read_text())
    @classmethod
    def from_environment(cls):
        path=os.environ.get('HANDY_REMAINING_SPEC')
        return cls(path) if path else None
    def external(self,row):
        for item in self.spec['sources'].get(row['question_id'],[]):
            try:
                p=Path(item['record']);mp=Path(item['manifest'])
                if not p.is_file():continue
                manifest=json.loads(mp.read_text());r=json.loads(p.read_text())
                expected=self.spec['expected_policy_identity']
                if any(manifest.get(k)!=v for k,v in expected.items()):continue
                if row['question_id'] not in manifest.get('question_ids',[]):continue
                if any(r.get(k)!=row[k] for k in ['question_id','instruction','input']):continue
                if r.get('context')!='tool_rollout' or r.get('simulation_only'):continue
                errors=[r.get('error','')]+[x.get('tool_error','') for x in r.get('trace',[])]
                if any('requires `accelerate`' in str(e) for e in errors):continue
                if r.get('stop_reason') not in {'final_answer','generation_error','turn_limit','question_timeout','tool_response_error','sample_error'}:continue
                json.dumps(r,allow_nan=False)
                return dict(r,reused_from_array=dict(record=str(p),manifest=str(mp),manifest_sha256=hashlib.sha256(mp.read_bytes()).hexdigest()))
            except (OSError,ValueError,KeyError,TypeError):continue
        return None
