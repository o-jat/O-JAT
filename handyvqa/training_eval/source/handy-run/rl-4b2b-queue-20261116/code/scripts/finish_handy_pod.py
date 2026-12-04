#!/usr/bin/env python3
"""Finish the authorized training pod only after remote and local preservation."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time
import urllib.error
import urllib.request

POD = 'cff176d6-ddff-4f19-82f3-83b8873fe1ab'
DEST = Path('/u/ziyir2/handy-run-20261109/artifacts')
KEY = Path('/tmp/handy-lium-closeout.key')
SSH = ['ssh', '-i', '/u/ziyir2/configs/lium_ed25519', '-o', 'IdentitiesOnly=yes',
       '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=30',
       '-o', 'HostKeyAlias=lium-pod-' + POD, '-p', '40249', 'root@185.31.217.26']
RUN = '/root/handy-runtime/runs/qwen3vl-8b-handyvqa-rl-010'
REPO = '/mnt/handy/code/GU_SFT'


def state(phase, **data):
    record = dict(phase=phase, time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pod_id=POD, **data)
    path = DEST / 'closeout-status.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(path)
    print(json.dumps(record), flush=True)


def remote(command, timeout=180):
    return subprocess.check_output(SSH + [command], text=True, timeout=timeout)


def python(code):
    return json.loads(remote('python3 -c ' + shlex.quote(code)))


def api(method):
    req = urllib.request.Request('https://lium.io/api/pods/' + POD, method=method,
                                 headers={'X-API-Key': KEY.read_text().strip()})
    with urllib.request.urlopen(req, timeout=45) as response:
        payload = response.read()
        return json.loads(payload) if payload else {}


def sha(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    probe = '''import json
from pathlib import Path
run=Path(%r)
rows=[json.loads(x) for x in (run/'rollouts/training-metrics.jsonl').read_text().splitlines()]
step=max(r.get('step',0) for r in rows)
launch=json.loads(Path('/root/handy-production-launch.json').read_text())
proc=Path('/proc')/str(launch['pid'])/'stat'
alive=proc.exists() and proc.read_text().split()[2]!='Z'
upload=run/'hf-upload.json'
publication=json.loads(upload.read_text()) if upload.exists() else {}
log=Path(launch['launch_log']).read_text()
print(json.dumps(dict(step=step,alive=alive,upload_status=publication.get('status'),
completed='Training and final publication completed:' in log)))
''' % RUN
    failures = 0
    while True:
        try:
            snapshot = python(probe)
            failures = 0
        except (subprocess.SubprocessError, ValueError, OSError) as exc:
            failures += 1
            state('connection_retry', attempts=failures, error_type=type(exc).__name__)
            if failures >= 10:
                raise RuntimeError('Cannot reach pod; no deletion attempted') from exc
            time.sleep(45)
            continue
        state('waiting_for_training_and_publication', **snapshot)
        if snapshot['completed'] and not snapshot['alive'] and snapshot['upload_status'] == 'complete':
            break
        if not snapshot['alive']:
            raise RuntimeError('Training/publication stopped before successful closeout; pod retained')
        time.sleep(45)
    state('collecting_final_audit')
    remote('python3 ' + REPO + '/scripts/audit_handy_run.py', timeout=300)
    audit = python("import json; from pathlib import Path; d=json.loads(Path('/root/handy-training-audit.json').read_text()); print(json.dumps({k:d.get(k) for k in ['phase','errors','latest_training_metrics','per_rank_completions']}))")
    if audit['errors'] or audit['latest_training_metrics'].get('step') != 118:
        raise RuntimeError('Final production audit needs attention; pod retained')
    if set(audit['per_rank_completions']) != {'0', '1', '2', '3'}:
        raise RuntimeError('Missing rollout records from a training rank')
    state('verifying_hf_and_collecting_logs', completed_step=118)
    remote('HF_HUB_OFFLINE=0 CUDA_VISIBLE_DEVICES= /tmp/handy-native-runtime/venv/bin/python '
           + REPO + '/scripts/collect_handy_closeout_logs.py', timeout=600)
    result = python("import json; from pathlib import Path; print(Path('/tmp/handy-closeout/result.json').read_text())")
    (DEST / 'final-closeout-result.json').write_text(json.dumps(result, indent=2))
    archive = Path(result['archive'])
    if not str(archive).startswith('/tmp/handy-closeout/') or archive.suffixes[-2:] != ['.tar', '.gz']:
        raise RuntimeError('Unexpected log archive path')
    local = DEST / archive.name
    state('downloading_final_logs', bytes=result['bytes'])
    scp = ['scp', '-i', '/u/ziyir2/configs/lium_ed25519', '-o', 'IdentitiesOnly=yes',
           '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'HostKeyAlias=lium-pod-' + POD,
           '-P', '40249', 'root@185.31.217.26:' + str(archive), str(local)]
    subprocess.run(scp, check=True, timeout=600)
    with local.open('rb') as stream:
        if sha(stream) != result['sha256'] or local.stat().st_size != result['bytes']:
            raise RuntimeError('Downloaded archive checksum mismatch')
    with tarfile.open(local, 'r:gz') as tar:
        inventories = [m for m in tar.getmembers() if m.name.endswith('/inventory.json')]
        if len(inventories) != 1:
            raise RuntimeError('Missing unique archive inventory')
        prefix = inventories[0].name.removesuffix('inventory.json')
        inventory = json.load(tar.extractfile(inventories[0]))
        required = {'run/rollouts/training-metrics.jsonl', 'run/hf-upload.json',
                    'publication/final-verification.json'}
        required.update('run/rollouts/completions-rank%d.jsonl' % r for r in range(4))
        if not required.issubset(inventory):
            raise RuntimeError('Final archive is missing required training records')
        for name, entry in inventory.items():
            member = tar.getmember(prefix + name)
            if member.size != entry['bytes'] or sha(tar.extractfile(member)) != entry['sha256']:
                raise RuntimeError('Archive member integrity check failed: ' + name)
    verification = dict(archive=str(local), archive_sha256=result['sha256'], inventory_files=len(inventory),
                        final_hf=result['final_verification'], audit=audit)
    (DEST / 'verified-before-pod-deletion.json').write_text(json.dumps(verification, indent=2))
    state('all_artifacts_verified', archive=str(local), final_commit=result['final_verification']['commit_sha'])
    pod = api('GET')
    if pod.get('id') != POD or '185.31.217.26' not in pod.get('ssh_connect_cmd', '') or '40249' not in pod.get('ssh_connect_cmd', ''):
        raise RuntimeError('Pod identity changed; deletion not attempted')
    deletion = api('DELETE')
    (DEST / 'pod-deletion-response.json').write_text(json.dumps(deletion, indent=2))
    for _ in range(20):
        try:
            pod = api('GET')
            deleted = str(pod.get('status', '')).upper() in {'DELETED', 'TERMINATED', 'REMOVED'}
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            pod = {'id': POD, 'status': 'NOT_FOUND'}
            deleted = True
        if deleted:
            (DEST / 'pod-after-deletion.json').write_text(json.dumps(pod, indent=2))
            state('complete_pod_deleted', archive=str(local),
                  final_commit=result['final_verification']['commit_sha'], pod_status=pod.get('status'))
            KEY.unlink(missing_ok=True)
            return
        time.sleep(15)
    state('deletion_requested_confirmation_pending', pod_status=pod.get('status'))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        state('needs_attention', error_type=type(exc).__name__, error=str(exc))
        raise
