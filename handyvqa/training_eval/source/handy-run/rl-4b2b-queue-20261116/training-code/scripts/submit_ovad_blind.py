"""Submit a six-category GPU pilot; only a passing pilot may launch all shards."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time
from gu_sft.ovad_blind import save, verify_plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--formal', action='store_true')
    args=p.parse_args()
    root=Path(args.root).resolve()
    plan=json.loads((root/'plan.json').read_text()); verify_plan(plan)
    repo=Path(__file__).resolve().parents[1]
    with (root/'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record=root/('formal-submission.json' if args.formal else 'pilot-submission.json')
        if record.exists(): raise FileExistsError('Already submitted: '+str(record))
        extra=[]
        if args.formal:
            pilot=json.loads((root/'pilot-result.json').read_text())
            if pilot.get('passed') is not True or pilot.get('tracking_complete') != 6:
                raise ValueError('Six-category native GPU pilot must pass first')
            extra=[f'--array=0-{len(plan["shards"])-1}%{plan["concurrency"]}']
        exports=f'ALL,OVAD_ROOT={root},OVAD_PILOT={int(not args.formal)},OVAD_AUTO_SUBMIT=1'
        result=subprocess.run(['sbatch','--parsable',f'--export={exports}',*extra,
            str(repo/'scripts/ovad_blind.slurm')],capture_output=True,text=True,check=True)
        job=result.stdout.strip().split(';')[0]
        submission=dict(job_id=job,submitted_at=time.time(),pilot=not args.formal)
        save(record,submission)
        if args.formal:
            result=subprocess.run(['sbatch','--parsable',f'--dependency=afterok:{job}',
                '--kill-on-invalid-dep=yes',f'--export=ALL,OVAD_ROOT={root}',
                str(repo/'scripts/ovad_blind_merge.slurm')],capture_output=True,text=True,check=True)
            submission['score_job_id']=result.stdout.strip().split(';')[0]
            save(record,submission)
        print(json.dumps(submission,indent=2))


if __name__=='__main__': main()
