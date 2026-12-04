#!/usr/bin/env python3
"""Restore pinned tool weights to scratch; verify SHA-256 before publishing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download

ROOT = Path('/scratch/ziyir2/GU_SFT/models/tools')
EXISTING = Path('/u/ziyir2/VAD-RL/TubeletGraph/_ckpts')
ASSETS = [
    ('sam2.1_hiera_large.pt', '2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318', None),
    ('CropFormer_hornet_3x_03823a.pth', '71915b7e9dc63fc662b32c59dff513530a06221c3b22f6de7ff4d6ef82df1128', None),
    ('fcclip_cocopan.pth', '241c141e0fec7f3be7e06915daee60807502de3b7ae8b8cbef2560d6df346257', None),
    ('sam3.pt', '9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e',
     ('facebook/sam3', '3c879f39826c281e95690f02c7821c4de09afae7')),
    ('open_clip_model.safetensors', '1a8e47bdefd6d36202ec66a8975edda9e3c89560bcd1ecefe6f676311637a671',
     ('laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup', '654d0f80ff73c58e7281a3ca7dc425589049e2e1')),
]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sam3-source', type=Path, help='Existing authorized sam3.pt; verified against the pinned checksum')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for name, expected, remote in ASSETS:
        try:
            dest = ROOT / name
            if dest.exists():
                if digest(dest) != expected:
                    raise ValueError('Existing destination hash mismatch; refusing overwrite')
            else:
                if name == 'sam3.pt' and args.sam3_source:
                    source = args.sam3_source
                elif remote:
                    print(f'Downloading {remote[0]} at {remote[1]}: {name}', flush=True)
                    source = Path(hf_hub_download(remote[0], filename=name, revision=remote[1],
                                                 local_dir=ROOT / '.downloads' / remote[0].replace('/', '--')))
                else:
                    source = EXISTING / name
                if digest(source) != expected:
                    raise ValueError('Source checksum mismatch')
                partial = ROOT / (name + '.partial')
                shutil.copyfile(source, partial)
                if digest(partial) != expected:
                    raise ValueError('Copied checksum mismatch')
                os.replace(partial, dest)
            results.append(dict(file=name, bytes=dest.stat().st_size, sha256=expected, source=remote or str(EXISTING / name)))
            print(f'Verified {name}', flush=True)
        except Exception as exc:
            failures.append(dict(file=name, error=type(exc).__name__ + ': ' + str(exc).splitlines()[0]))
            print(f'Failed {name}: {failures[-1]["error"]}', flush=True)
    (ROOT / 'restore_manifest.json').write_text(json.dumps(dict(verified=results, failures=failures), indent=2) + '\n')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
