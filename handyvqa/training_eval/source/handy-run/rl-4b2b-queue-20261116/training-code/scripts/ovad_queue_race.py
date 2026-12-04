"""Elect a full-evaluation route only after real native results are durable."""
import argparse
from contextlib import contextmanager
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from gu_sft.ovad_blind import save,validate_record,verify_plan


@contextmanager
def lock(campaign):
    with (Path(campaign)/'control.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        yield


def configuration(campaign):
    return json.loads((Path(campaign)/'campaign.json').read_text())


def winner(campaign):
    path=Path(campaign)/'winner.json'
    return json.loads(path.read_text()) if path.exists() else None


def eligible(campaign,route):
    cfg=configuration(campaign)
    if route not in cfg['routes']:
        raise ValueError('Unregistered O-VAD queue route')
    proof=winner(campaign)
    return not proof or proof['route']==route


def healthy_results(root):
    root=Path(root)
    plan=json.loads((root/'plan.json').read_text())
    verify_plan(plan)
    if plan['source'] not in sys.path:sys.path.insert(0,plan['source'])
    items={row['question_id']:row for row in plan['items']}
    results=[]
    seen=set()
    for path in sorted(root.glob('shards/*/records/*.json')):
        row=json.loads(path.read_text())
        qid=row['question_id']
        if qid in seen:
            raise ValueError('Duplicate O-VAD result across shards')
        seen.add(qid)
        validate_record(row,items[qid])
        if row['status'] not in ('answered','abstained'):
            continue
        evidence=Path(row['evidence_dir'])
        original=json.loads((evidence/'result.json').read_text())
        if (original.get('native_tracking_completed') is not True
                or original.get('private_supervision_used') is not False
                or type(original.get('model_calls')) is not int or original['model_calls']<1):
            raise ValueError('Native tracking/model-call evidence is missing')
        for key in ('report','answer','confidence','status'):
            if original[key]!=row[key]:raise ValueError('Saved prediction disagrees with native result')
        # Validate the exact raw final response, not only the normalized record.
        from gu_sft.ovad_protocol import parse_response
        raw=parse_response(original['response'],'report',None,len(items[qid]['options']))
        decoded=json.loads(raw)
        if any(decoded[key]!=row[key] for key in ('report','answer','confidence')):
            raise ValueError('Native final response disagrees with prediction')
        calls=list((evidence/'vlm_responses').glob('*/*.json'))
        if len(calls)!=original['model_calls']:
            raise ValueError('Native model-call journal is incomplete')
        for call in calls:
            request=json.loads(call.read_text())
            if (request.get('private_supervision_used') is not False
                    or request.get('question_id')!=qid or request.get('model')!=plan['model']):
                raise ValueError('Native model-call journal failed validation')
        results.append(dict(question_id=qid,record=str(path),evidence_dir=str(evidence),
                            model_calls=original['model_calls'],status=row['status']))
    return results


def route_job_ids(cfg,exclude=None):
    return [job for name,route in cfg['routes'].items() if name!=exclude for job in route['jobs']]


def active_jobs(ids):
    if not ids:return []
    # Query our active queue rather than completed/cancelled IDs: Slurm can
    # reject --jobs once all of those array masters have left the queue.
    result=subprocess.run(['squeue','-h','--user='+str(os.getuid()),'-o','%F'],
                          capture_output=True,text=True,check=True,timeout=30)
    # %F is the array master ID even for compact pending task expressions.
    return sorted(set(result.stdout.split()).intersection(ids))


def enforce_winner(campaign):
    cfg=configuration(campaign);proof=winner(campaign)
    if not proof:return False
    route=proof['route']
    if route not in cfg['routes'] or len(proof['healthy_results'])<cfg['min_successful_samples']:
        raise ValueError('Invalid O-VAD winner proof')
    losers=active_jobs(route_job_ids(cfg,exclude=route))
    if losers:
        result=subprocess.run(['scancel','--quiet',*losers],capture_output=True,text=True,timeout=30)
        if result.returncode and active_jobs(losers):
            raise RuntimeError('Could not cancel competing O-VAD arrays: '+result.stderr)
    # Start serially for health validation, then use the existing concurrency=4.
    for job in active_jobs(cfg['routes'][route]['jobs']):
        subprocess.run(['scontrol','update','JobId='+job,
                        'ArrayTaskThrottle='+str(cfg['concurrency'])],
                       capture_output=True,text=True,check=True,timeout=30)
    return True


def confirm(campaign,route):
    campaign=Path(campaign)
    cfg=configuration(campaign)
    if route not in cfg['routes']:raise ValueError('Unregistered O-VAD queue route')
    if not winner(campaign):
        evidence=healthy_results(cfg['routes'][route]['root'])
        if len(evidence)<cfg['min_successful_samples']:return False
        with lock(campaign):
            if not winner(campaign):
                save(campaign/'winner.json',dict(version=1,route=route,
                    array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'),
                    validated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    healthy_results=evidence[:cfg['min_successful_samples']],
                    rule='three complete native results, raw final JSON and model-call journals verified'))
    enforce_winner(campaign)
    return winner(campaign)['route']==route


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['eligible','confirm'])
    p.add_argument('--campaign',required=True);p.add_argument('--route',required=True)
    args=p.parse_args()
    if args.command=='eligible':
        raise SystemExit(0 if eligible(args.campaign,args.route) else 99)
    confirm(args.campaign,args.route)


if __name__=='__main__':main()
