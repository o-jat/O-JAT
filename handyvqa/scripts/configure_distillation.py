#!/usr/bin/env python3
"""Generate local absolute paths without changing the shared configuration template."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from task_data import atomic_text
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, default=ROOT/'configs/handyvqa.local.yaml')
a = p.parse_args()
if a.output.exists():
    p.error('Output exists; edit it or choose another --output')
text = (ROOT/'configs/handyvqa.template.yaml').read_text().replace('@REPO_ROOT@', str(ROOT))
import yaml
yaml.safe_load(text)
atomic_text(a.output, text)
print(a.output)
