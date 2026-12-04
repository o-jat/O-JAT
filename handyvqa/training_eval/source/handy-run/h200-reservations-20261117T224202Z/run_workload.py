#!/usr/bin/env python3
"""Run the assigned workload once; release this reservation if absent or invalid."""
import datetime, fcntl, json, os, pathlib, subprocess, sys, time
base=pathlib.Path(__file__).resolve().parent
slot=sys.argv[1]
if slot not in {'1','2','3','4'}: raise SystemExit('Invalid reservation slot')
job=os.environ.get('SLURM_JOB_ID')
if not job: raise SystemExit('Slurm allocation required')
lock=(base / ('slot-'+slot+'.execution.lock')).open('a+')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
config=base / ('workload-'+slot+'.json')
state=base / ('status-'+slot+'.json')
def record(phase, **kw):
    value=dict(job_id=job, slot=slot, phase=phase, host=os.uname().nodename,
               pid=os.getpid(), observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **kw)
    tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');os.replace(tmp,state)
    print(json.dumps(value),flush=True)
record('checking_workload', config_path=str(config))
while True:
    try:
        cfg=json.loads(config.read_text())
        argv=cfg.get('argv')
        if argv is None:
            record('no_workload_releasing');raise SystemExit(0)
        if not isinstance(argv,list) or not argv or not all(isinstance(x,str) and x for x in argv):
            raise ValueError('argv must be null or a nonempty list of strings')
        cwd=cfg.get('cwd',str(base))
        if not pathlib.Path(cwd).is_dir():raise ValueError('cwd is not a directory')
        expected=cfg.get('job_id')
        if expected is not None and str(expected)!=job:raise ValueError('Assigned job_id does not match allocation')
    except (OSError,ValueError,TypeError) as exc:
        record('invalid_workload_releasing',error=str(exc));raise SystemExit(1)
    (base / ('launched-'+job+'.json')).write_text(json.dumps(cfg,indent=2)+'\n')
    record('workload_launching',argv=argv,cwd=cwd)
    try:
        rc=subprocess.call(argv,cwd=cwd,env=dict(os.environ))
    except OSError as exc:
        record('workload_failed',error=str(exc));raise SystemExit(1)
    record('workload_exited',returncode=rc)
    raise SystemExit(rc if rc>=0 else 128-rc)
