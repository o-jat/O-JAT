"""Process one model stage for a question cohort; waits and model loads are excluded."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
from contextlib import contextmanager

D=Path(__file__).resolve().parent;sys.path.insert(0,str(D/'code'))
from gu_sft import tool_worker as ops
from gu_sft.rollout import atomic_json

class BudgetExpired(BaseException):pass

@contextmanager
def env_for(values):
    old={k:os.environ.get(k) for k in values};os.environ.update(values)
    try:yield
    finally:
        for k,v in old.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v

def main():
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);a=p.parse_args()
    request=json.loads(Path(a.request).read_text());phase=request['phase']
    for item in request['items']:
        context=item['context'];config=context['config'];sys.path.insert(0,config['repo'])
        env=dict(item['env'],QWEN_MODEL_PATH=config['track_model' if phase=='track' else 'qwen_model'])
        budget=item['budget_seconds'];started=time.monotonic()
        def expired(signum,frame):raise BudgetExpired()
        old=signal.signal(signal.SIGALRM,expired)
        try:
            if budget<=0:raise BudgetExpired()
            signal.setitimer(signal.ITIMER_REAL,budget)
            with env_for(env):
                if phase=='track':value=ops.track_native(config,context['state'],context['audit_path'])
                else:value=ops.orchestrator_observation(**context,native=item['native'])
            result=dict(value=value)
        except BudgetExpired:
            result=dict(error=dict(error='Active tracking budget exhausted',failure_kind='tool_timeout'))
        except Exception as exc:
            result=dict(error=ops.failure_payload(exc,[]))
        finally:
            signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)
        result['active_seconds']=time.monotonic()-started;atomic_json(item['response'],result)
        print(json.dumps(dict(question_id=item['question_id'],phase=phase,active_seconds=result['active_seconds'],error=result.get('error'))),flush=True)

if __name__=='__main__':main()
