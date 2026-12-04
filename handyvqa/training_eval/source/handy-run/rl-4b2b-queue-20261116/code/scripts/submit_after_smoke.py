"""Submit once: after smoke validation, or prequeue with a success-only dependency."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess

from gu_sft.rollout import atomic_json
from scripts.check_eval_ready import main as check_ready


def main(dependency_smoke=None):
    if os.environ.get('VALIDATION_MODE') != 'gpu-smoke':
        raise ValueError('Automatic submission requires real GPU smoke validation')
    root = Path(os.environ['EVAL_ROOT'])
    with (root/'formal-submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = root/'formal-submission.json'
        if marker.exists():
            print('Submission already recorded; no duplicate array submitted: ' + str(marker))
            return
        if dependency_smoke is None:
            check_ready()
        elif not re.fullmatch(r'[0-9]+', str(dependency_smoke)):
            raise ValueError('Expected a numeric smoke job ID')
        shards, concurrency = int(os.environ['NUM_SHARDS']), int(os.environ['CONCURRENCY'])
        if not 0 < concurrency <= shards:
            raise ValueError('Invalid shard/concurrency configuration')
        command = ['sbatch','--parsable','--export=ALL',f'--array=0-{shards-1}%{concurrency}']
        if dependency_smoke is not None:
            command += [f'--dependency=afterok:{dependency_smoke}', '--kill-on-invalid-dep=yes']
        command += ['scripts/evaluate_sft_formal.slurm']
        record = dict(status='submitting', smoke_job_id=dependency_smoke or os.environ.get('SLURM_JOB_ID'),
                      submission_mode='afterok_dependency' if dependency_smoke else 'validated_smoke',
                      cancel_on_smoke_failure=dependency_smoke is not None,
                      array_tasks=shards, concurrency=concurrency, command=command)
        # Preserve ambiguous submissions for inspection instead of risking duplicates.
        atomic_json(marker,record)
        result = subprocess.run(command, env=dict(os.environ,EVAL_MODE='formal',AUTO_SUBMIT_FORMAL='0'),
                                capture_output=True,text=True)
        job = result.stdout.strip()
        if result.returncode or not re.fullmatch(r'\d+(;[A-Za-z0-9_-]+)?',job):
            record.update(status='submission_failed_or_uncertain', stdout=result.stdout,stderr=result.stderr)
            atomic_json(marker,record)
            raise RuntimeError('Formal submission failed or returned an unexpected response; see '+str(marker))
        record.update(status='submitted',job_id=job.split(';')[0])
        atomic_json(marker,record)
        print('Formal evaluation array submitted: '+record['job_id'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-smoke', help='Prequeue; run only after this smoke job succeeds, otherwise cancel')
    main(parser.parse_args().dependency_smoke)
