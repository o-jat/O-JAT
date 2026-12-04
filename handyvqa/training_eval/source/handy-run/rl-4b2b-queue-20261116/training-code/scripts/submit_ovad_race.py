"""Submit every compatible GPU route directly for all public evaluation items."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess

from gu_sft.ovad_blind import save,verify_plan
from scripts.ovad_queue_race import configuration,lock


def submit_array(campaign,route,indices,throttle,repair_round=0):
    cfg=configuration(campaign);settings=cfg['routes'][route]
    exports=dict(OVAD_ROOT=settings['root'],OVAD_CAMPAIGN=str(Path(campaign).resolve()),
                 OVAD_ROUTE=route,OVAD_REPO=cfg['repo'],OVAD_PILOT='0',OVAD_AUTO_SUBMIT='0',
                 GU_SFT_VENV=cfg.get('server_venv','/scratch/ziyir2/GU_SFT/venvs/sft'))
    command=['sbatch','--parsable','--hold','--requeue','--open-mode=append',
        '--account='+settings['account'],'--partition='+settings['partition'],
        '--gres=gpu:'+settings['gpu']+':2','--mem=192G','--cpus-per-task=8','--time=04:00:00',
        '--array='+','.join(map(str,indices))+'%'+str(throttle),
        '--job-name=ovad545-'+route+'-r'+str(repair_round),
        '--export=ALL,'+','.join(k+'='+v for k,v in exports.items())]
    if settings.get('exclude'):command.append('--exclude='+settings['exclude'])
    command.append(str(Path(cfg['repo'])/'scripts/ovad_blind.slurm'))
    reply=subprocess.run(command,check=True,capture_output=True,text=True)
    job=reply.stdout.strip().split(';')[0]
    if not job.isdigit():raise ValueError('Unexpected sbatch response: '+reply.stdout)
    return job,command


def submit_finalizer(campaign,dependency,repair_round=0,route=None):
    cfg=configuration(campaign)
    command=['sbatch','--parsable','--hold','--account=ziyir2-ic','--partition=scavenger',
             '--dependency=afterany:'+':'.join(dependency),'--kill-on-invalid-dep=yes',
             '--job-name=ovad545-finalize-r'+str(repair_round),
             '--export=ALL,OVAD_CAMPAIGN='+str(Path(campaign).resolve())+',OVAD_REPO='+cfg['repo']+
             ',OVAD_REPAIR_ROUND='+str(repair_round)+',OVAD_FINAL_ROUTE='+(route or '')+
             ',GU_SFT_VENV='+cfg.get('server_venv','/scratch/ziyir2/GU_SFT/venvs/sft'),
             str(Path(cfg['repo'])/'scripts/ovad_race_finalize.slurm')]
    reply=subprocess.run(command,check=True,capture_output=True,text=True)
    job=reply.stdout.strip().split(';')[0]
    if not job.isdigit():raise ValueError('Unexpected sbatch response')
    return job,command


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True)
    args=p.parse_args();campaign=Path(args.campaign).resolve()
    with lock(campaign):
        cfg=configuration(campaign)
        if any(route['jobs'] for route in cfg['routes'].values()):raise ValueError('Campaign already submitted')
        for name,route in cfg['routes'].items():
            plan=json.loads((Path(route['root'])/'plan.json').read_text());verify_plan(plan)
            if plan['total']!=545 or len(set(q for shard in plan['shards'] for q in shard))!=545:
                raise ValueError('Every route must cover all 545 public questions')
            job,command=submit_array(campaign,name,range(len(plan['shards'])),1)
            route['jobs']=[job];route['submission_command']=command
            save(campaign/'campaign.json',cfg)
        jobs=[r['jobs'][0] for r in cfg['routes'].values()]
        finalizer,command=submit_finalizer(campaign,jobs)
        cfg['finalizer_jobs']=[finalizer];cfg['finalizer_submission_command']=command
        cfg['submitted_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        save(campaign/'campaign.json',cfg)
    # All arrays were registered on hold before any allocation can run.
    subprocess.run(['scontrol','release',finalizer],check=True,capture_output=True,text=True)
    for job in jobs:subprocess.run(['scontrol','release',job],check=True,capture_output=True,text=True)
    print(json.dumps(dict(routes={name:route['jobs'] for name,route in cfg['routes'].items()},
                          finalizer_job=finalizer,questions_per_route=545),indent=2))


if __name__=='__main__':main()
