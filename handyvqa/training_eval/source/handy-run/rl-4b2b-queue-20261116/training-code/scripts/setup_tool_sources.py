#!/usr/bin/env python3
"""Copy VAD sources to scratch and apply compatibility-only build patches."""
import hashlib
import json
from pathlib import Path
import re
import shutil

SOURCE = Path('/u/ziyir2/VAD-RL/TubeletGraph/thirdparty')
TARGET = Path('/scratch/ziyir2/GU_SFT/tools/thirdparty')


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    patches = []
    for name in ('detectron2', 'sam2', 'sam3', 'Entity', 'fc-clip'):
        dest = TARGET / name
        if not dest.exists():
            shutil.copytree(SOURCE / name, dest, symlinks=True,
                            ignore=shutil.ignore_patterns('.git', '__pycache__', '*.pyc', '*.so', 'build', '*.egg-info'))
    # SAM2/SAM3 need iopath >=0.1.10; extend D2's conservative metadata bound.
    setup = TARGET / 'detectron2/setup.py'
    before = setup.read_text()
    after = before.replace('iopath>=0.1.7,<0.1.10', 'iopath>=0.1.7,<=0.1.10')
    if before != after:
        setup.write_text(after)
        patches.append(str(setup))
    for package, module in (('Entity/Entityv2/CropFormer', 'mask2former'), ('fc-clip', 'fcclip')):
        root = TARGET / package / module / 'modeling/pixel_decoder/ops/src'
        for path in root.rglob('*'):
            if path.suffix not in ('.h', '.cuh', '.cu', '.cpp'):
                continue
            before = path.read_text()
            after = before.replace('.type().is_cuda()', '.is_cuda()')
            after = re.sub(r'(AT_DISPATCH_\w+\()([A-Za-z_]\w*)\.type\(\)', r'\1\2.scalar_type()', after)
            after = after.replace('THC/THCAtomics.cuh', 'ATen/cuda/Atomic.cuh')
            if before != after:
                path.write_text(after)
                patches.append(str(path))
    manifest = TARGET.parent / 'source-patches.json'
    previous = json.loads(manifest.read_text()) if manifest.exists() else []
    entries = {r['path']: r for r in previous}
    for filename in patches:
        entries[filename] = dict(path=filename, sha256=hashlib.sha256(Path(filename).read_bytes()).hexdigest())
    manifest.write_text(json.dumps(list(entries.values()), indent=2) + '\n')
    print(f'Scratch sources ready: {TARGET}; {len(patches)} compatibility patches applied')


if __name__ == '__main__':
    main()
