#!/usr/bin/env python3
"""Pin and publish a completed intermediate model, without interrupting training."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))
from gu_sft.rl_checkpoint import is_complete_checkpoint
from gu_sft.rl_publish import export_files, _write_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--repo-id', default='Joshkn/Handyvqa-Qwen-8B-RL')
    args = parser.parse_args()
    status = args.staging.parent / (args.staging.name + '-upload.json')
    base = dict(checkpoint=str(args.checkpoint), staging=str(args.staging),
                repo_id=args.repo_id, revision=args.revision)
    try:
        if not is_complete_checkpoint(args.checkpoint):
            raise ValueError('Checkpoint is not a complete distributed save')
        names = export_files(args.checkpoint)
        args.staging.mkdir(parents=True, exist_ok=False)
        _write_status(status, dict(base, status='pinning'))
        # Hard links keep immutable weights alive after trainer rotation, without
        # a second weight copy or any change to the live checkpoint directory.
        for name in names:
            os.link(args.checkpoint / name, args.staging / name)
        visual = args.checkpoint.parent / 'gu_sft_config.json'
        if visual.is_file():
            shutil.copy2(visual, args.staging / visual.name)
        step = int(args.checkpoint.name.split('-')[-1])
        (args.staging / 'README.md').write_text(
            '---\nlibrary_name: transformers\ntags:\n- reinforcement-learning\n---\n\n'
            f'# HanDyVQA Qwen 8B RL — intermediate step {step}\n\n'
            'Intermediate model and processor export from a completed training checkpoint.\n'
            'This branch does not contain optimizer, scheduler, or RNG states; '
            'it supports inference and restarting training from these weights, '
            'not exact continuation of the optimizer state.\n')
        names = export_files(args.staging)
        expected = {name: (args.staging / name).stat().st_size for name in names}
        base.update(step=step, files=expected, bytes=sum(expected.values()),
                    optimizer_state_included=False)
        from huggingface_hub import HfApi
        token_path = Path(os.environ.get('HF_TOKEN_PATH', '/mnt/handy/.credentials/huggingface/token'))
        api = HfApi(token=token_path.read_text().strip())
        api.create_branch(repo_id=args.repo_id, branch=args.revision, exist_ok=True)
        for attempt in range(1, 4):
            _write_status(status, dict(base, status='uploading', attempt=attempt))
            try:
                commit = api.upload_folder(
                    repo_id=args.repo_id, revision=args.revision,
                    folder_path=str(args.staging), allow_patterns=names,
                    commit_message=f'Back up completed RL model checkpoint at step {step}',
                )
                info = api.model_info(args.repo_id, revision=commit.oid, files_metadata=True)
                remote = {f.rfilename: f.size for f in info.siblings}
                if any(remote.get(name) != size for name, size in expected.items()):
                    raise RuntimeError('Remote file inventory does not match uploaded model export')
                result = dict(base, status='complete', commit_sha=commit.oid,
                              commit_url=commit.commit_url, remote_sizes_verified=True)
                _write_status(status, result)
                print(json.dumps(result), flush=True)
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * attempt)
    except Exception as exc:
        _write_status(status, dict(base, status='failed', error_type=type(exc).__name__))
        raise


if __name__ == '__main__':
    main()
