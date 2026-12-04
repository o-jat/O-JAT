#!/usr/bin/env python3
"""Collect completed production-run evidence before the pod is removed."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))
from gu_sft.rl_publish import export_files


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=Path('/tmp/handy-closeout'))
    args = parser.parse_args()
    launch = json.loads(Path('/root/handy-production-launch.json').read_text())
    run = Path(launch['checkpoint_directory'])
    publication = json.loads((run / 'hf-upload.json').read_text())
    if publication['status'] != 'complete':
        raise RuntimeError('Final model upload has not completed')
    launcher_log = Path(launch['launch_log']).read_text()
    if 'Training and final publication completed:' not in launcher_log:
        raise RuntimeError('Production launcher has not reported successful completion')
    metrics = [json.loads(line) for line in (run / 'rollouts/training-metrics.jsonl').read_text().splitlines()]
    if not metrics or max(row.get('step', 0) for row in metrics) != 118:
        raise RuntimeError('Expected production training step 118 has not been recorded')
    final_files = export_files(run / 'final')
    expected = {name: (run / 'final' / name).stat().st_size for name in final_files}
    from huggingface_hub import HfApi
    info = HfApi().model_info(publication['repo_id'], revision=publication['commit_sha'], files_metadata=True)
    remote = {f.rfilename: f.size for f in info.siblings}
    missing = {name: size for name, size in expected.items() if remote.get(name) != size}
    if missing:
        raise RuntimeError('HF final export has missing or size-mismatched files')
    stamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime())
    root = args.destination / ('final-logs-' + stamp)
    root.mkdir(parents=True, exist_ok=False)
    sources = []
    for p in (run / 'rollouts').glob('*.jsonl'):
        sources.append((p, 'run/rollouts/' + p.name))
    for name in ['hf-upload.json', 'final-rollout-summary.json']:
        sources.append((run / name, 'run/' + name))
    for cp in run.glob('checkpoint-*'):
        for name in ['trainer_state.json', 'checkpoint_complete.json']:
            if (cp / name).exists():
                sources.append((cp / name, 'run/' + cp.name + '/' + name))
    for log_dir in [Path(launch['launch_log']).parent, Path('/tmp/handy-training-logs/rl-20261109-194700')]:
        for p in log_dir.rglob('*'):
            if p.is_file():
                sources.append((p, 'logs/' + str(p.relative_to('/tmp/handy-training-logs'))))
    for name in ['handy-production-launch.json', 'handy-training-audit.json', 'handy-training-audit.log']:
        sources.append((Path('/root') / name, 'audit/' + name))
    for p in Path('/root/handy-runtime/hf-staging').glob('*-upload.json'):
        sources.append((p, 'publication/' + p.name))
    for src, name in sources:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    verification = dict(repo_id=publication['repo_id'], commit_sha=publication['commit_sha'],
                        commit_url=publication['commit_url'], final_files=expected,
                        remote_sizes_verified=True, completed_step=118,
                        exact_optimizer_resume_backup=False,
                        deliberately_excluded=['optimizer tensors', 'model caches', 'frame caches', 'credentials',
                                               'judge HTTP authentication state files'])
    (root / 'publication/final-verification.json').parent.mkdir(exist_ok=True)
    (root / 'publication/final-verification.json').write_text(json.dumps(verification, indent=2))
    inventory = {str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=digest(p))
                 for p in root.rglob('*') if p.is_file()}
    (root / 'inventory.json').write_text(json.dumps(inventory, indent=2))
    archive = root.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(root, arcname=root.name)
    result = dict(archive=str(archive), bytes=archive.stat().st_size, sha256=digest(archive),
                  files=len(inventory), final_verification=verification)
    (args.destination / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
