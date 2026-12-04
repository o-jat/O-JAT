#!/usr/bin/env python3
"""Restore the pinned runtime from the persistent volume on a fresh Lium pod."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

STORAGE = Path('/mnt/handy')
RUNTIME = Path('/root/handy-runtime')


def main():
    manifest = json.loads((STORAGE / 'environment/manifest.json').read_text())
    marker = RUNTIME / 'restored-environment.json'
    python = RUNTIME / 'venv/bin/python'
    restored = json.loads(marker.read_text()) if marker.exists() else {}
    if restored.get('sha256') != manifest['sha256'] or not python.is_file():
        RUNTIME.mkdir(parents=True, exist_ok=True)
        # Read the large S3 object once; verify before extraction or execution.
        archive = RUNTIME / 'restore-environment.tar.gz'
        h = hashlib.sha256()
        size = 0
        print('Restoring pinned Python/PyTorch/CUDA runtime from /mnt/handy ...', flush=True)
        with Path(manifest['archive']).open('rb') as source, archive.open('wb') as target:
            while data := source.read(16 * 1024 * 1024):
                h.update(data)
                size += len(data)
                target.write(data)
        if size != manifest['bytes'] or h.hexdigest() != manifest['sha256']:
            raise RuntimeError('Persistent environment archive checksum mismatch')
        subprocess.run(['tar', '-xzf', str(archive), '-C', str(RUNTIME), '--no-same-owner'], check=True)
        marker.write_text(json.dumps(manifest, indent=2) + '\n')
        archive.unlink()
    # Resolve directory aliases before constructing loader paths. Each missing
    # library lookup through the encrypted mount can otherwise block startup.
    venv = (RUNTIME / 'venv').resolve()
    cuda = (RUNTIME / 'cuda').resolve()
    python = venv / 'bin/python'
    env = os.environ.copy()
    env.update(GU_SFT_STORAGE=str(STORAGE), GU_SFT_REPO=str(STORAGE / 'code/GU_SFT'),
               GU_SFT_VENV=str(venv), CUDA_HOME=str(cuda),
               PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1',
               PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    env.pop('PYTHONPATH', None)
    env['PATH'] = ':'.join([str(venv / 'bin'), str(cuda / 'bin'), env.get('PATH', '')])
    native = venv / 'lib/python3.11/site-packages'
    libs = [str(cuda / 'lib64'), str(native / 'torch/lib')]
    libs.extend(str(p) for p in (native / 'nvidia').glob('*/lib'))
    libs.extend(p for p in env.get('LD_LIBRARY_PATH', '').split(':') if p)
    env['LD_LIBRARY_PATH'] = ':'.join(dict.fromkeys(str(Path(p).resolve()) for p in libs))
    env.setdefault('HF_TOKEN_PATH', str(STORAGE / '.credentials/huggingface/token'))
    if not shutil.which('g++', path=env['PATH']):
        raise RuntimeError('Install build-essential on this pod; DeepSpeed needs g++ for its optimizer')
    launcher = STORAGE / 'code/GU_SFT/scripts/launch_handy_rl.py'
    os.execve(str(python), [str(python), str(launcher), *sys.argv[1:]], env)


if __name__ == '__main__':
    main()
