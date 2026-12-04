"""Recurring O-VAD progress audit and retry of proven-winner queue cancellation."""
import argparse
from collections import Counter
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from gu_sft.ovad_blind import save,verify_plan,sha
from scripts.ovad_queue_race import configuration,confirm,enforce_winner,winner
from scripts.ovad_race_finalize import inspect


def poll(campaign):
    campaign=Path(campaign);cfg=configuration(campaign);routes={};errors=[]
    changed=[name for name,digest in cfg.get('source_sha256',{}).items()
             if not (Path(cfg['repo'])/name).is_file() or sha(Path(cfg['repo'])/name)!=digest]
    if changed:errors.append('Frozen control/source files changed: '+', '.join(changed))
    for name,settings in cfg['routes'].items():
        try:
            missing,records=inspect(settings['root'])
            routes[name]=dict(completed=len(records),total=545,missing_shards=len(missing),
                             status_counts=dict(Counter(r['status'] for r in records)))
            if not winner(campaign):confirm(campaign,name)
        except Exception as exc:errors.append(name+': '+type(exc).__name__+': '+str(exc))
    if winner(campaign):
        try:enforce_winner(campaign)
        except Exception as exc:errors.append('Queue control: '+str(exc))
    jobs=[job for route in cfg['routes'].values() for job in route['jobs']]+cfg.get('finalizer_jobs',[])
    queue=subprocess.run(['squeue','-h','-j',','.join(jobs),'-o','%F|%i|%T|%R'],capture_output=True,text=True,timeout=30)
    complete=(campaign/'complete.json').exists()
    return dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                watcher_pid=os.getpid(),watcher_host=socket.gethostname(),interval_seconds=60,
                status='complete' if complete else ('needs_attention' if errors else 'queued_or_running'),
                routes=routes,winner=winner(campaign),errors=errors,queue=queue.stdout.splitlines(),
                all_545_questions_planned=True,sample_failures_do_not_stop_evaluation=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--once',action='store_true')
    args=p.parse_args();campaign=Path(args.campaign)
    while True:
        try:result=poll(campaign)
        except Exception as exc:
            result=dict(status='monitor_error',errors=[type(exc).__name__+': '+str(exc)],
                        updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),watcher_pid=os.getpid())
        save(campaign/'live-status.json',result)
        with (campaign/'monitor-history.jsonl').open('a') as stream:
            stream.write(json.dumps(result)+'\n');stream.flush()
        if args.once or result.get('status')=='complete':break
        time.sleep(60)


if __name__=='__main__':main()
