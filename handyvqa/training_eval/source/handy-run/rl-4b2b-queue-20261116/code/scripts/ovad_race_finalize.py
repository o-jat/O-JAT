"""Repair missing infrastructure shards, then freeze and score all 545 outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

from gu_sft.ovad_blind import save,validate_record,verify_plan
from scripts.ovad_queue_race import configuration,lock,winner
from scripts.submit_ovad_race import submit_array,submit_finalizer


def inspect(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text());verify_plan(plan)
    by_id={r['question_id']:r for r in plan['items']}
    missing=[];records=[]
    for index,ids in enumerate(plan['shards']):
        bad=False
        for qid in ids:
            path=root/f'shards/{index:03d}/records/{qid}.json'
            try:
                record=json.loads(path.read_text());validate_record(record,by_id[qid]);records.append(record)
            except (OSError,ValueError,TypeError,KeyError,RecursionError):bad=True
        if bad:missing.append(index)
    return missing,records


def finalize(campaign,repair_round=0,route=None):
    campaign=Path(campaign);cfg=configuration(campaign);proof=winner(campaign)
    if proof:route=proof['route']
    if route is None:
        # All competing arrays have terminated. Even if no route had three
        # successful samples, sample failures do not prevent final scoring.
        ranked=[]
        for name,settings in cfg['routes'].items():
            missing,records=inspect(settings['root'])
            good=sum(r['status'] in ('answered','abstained') for r in records)
            ranked.append((len(records),good,name))
        route=max(ranked)[2]
    root=Path(cfg['routes'][route]['root']);missing,records=inspect(root)
    if missing:
        if repair_round>=cfg['max_infrastructure_repairs']:
            save(campaign/'needs-attention.json',dict(route=route,missing_shards=missing,
                reason='Repeated allocation/setup failures left questions without terminal records'))
            raise RuntimeError('Infrastructure retries exhausted; predictions remain incomplete')
        with lock(campaign):
            cfg=configuration(campaign)
            job,command=submit_array(campaign,route,missing,cfg['concurrency'],repair_round+1)
            cfg['routes'][route]['jobs'].append(job)
            cfg.setdefault('repair_submissions',[]).append(dict(route=route,job=job,shards=missing,command=command))
            save(campaign/'campaign.json',cfg)
            next_job,final_command=submit_finalizer(campaign,[job],repair_round+1,route)
            cfg.setdefault('finalizer_jobs',[]).append(next_job);save(campaign/'campaign.json',cfg)
        subprocess.run(['scontrol','release',next_job],check=True,capture_output=True,text=True)
        subprocess.run(['scontrol','release',job],check=True,capture_output=True,text=True)
        return dict(status='repairing_missing_shards',route=route,job=job,shards=missing)
    save(campaign/'selected-output.json',dict(route=route,root=str(root),total=len(records),
         healthy_route_validated=bool(proof),status_counts=dict(Counter(r['status'] for r in records))))
    if not (root/'predictions.frozen.json').exists():
        subprocess.run([sys.executable,'-m','gu_sft.ovad_blind','merge','--root',str(root)],check=True)
    if not (root/'metrics.json').exists():
        subprocess.run([sys.executable,'-m','gu_sft.ovad_score','--root',str(root),'--key',cfg['scoring_key']],check=True)
    metrics=json.loads((root/'metrics.json').read_text())
    if metrics['metrics']['overall']['total']!=545:raise ValueError('Final evaluation denominator is not 545')
    shutil.copy2(root/'metrics.json',campaign/'metrics.json')
    result=dict(status='complete',route=route,root=str(root),questions=545,
                overall=metrics['metrics']['overall'],predictions_sha256=metrics['predictions_sha256'])
    save(campaign/'complete.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True)
    p.add_argument('--repair-round',type=int,default=0);p.add_argument('--route')
    args=p.parse_args();print(json.dumps(finalize(args.campaign,args.repair_round,args.route),indent=2))


if __name__=='__main__':main()
