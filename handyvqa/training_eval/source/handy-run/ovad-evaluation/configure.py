#!/usr/bin/env python3
"""Write destination paths; does not load models, read labels or run evaluation."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--questions', required=True, type=Path)
    p.add_argument('--tool-weights', required=True, type=Path)
    p.add_argument('--worker-python', required=True, type=Path)
    p.add_argument('--timeout', type=int, default=1800)
    args = p.parse_args()
    worker = str(args.worker_python.absolute())
    native = (ROOT/'config/native.original.yaml').read_text()
    for old, new in {
        '/scratch/ziyir2/GU_SFT/tools/thirdparty': str(ROOT/'thirdparty'),
        '/scratch/ziyir2/GU_SFT/models/tools': str(args.tool_weights.resolve()),
        '/scratch/ziyir2/GU_SFT/venvs/tools/bin/python': worker,
    }.items():
        native = native.replace(old, new)
    (ROOT/'config/native.yaml').write_text(native)
    config = dict(source=str(ROOT/'native'), native_config=str(ROOT/'config/native.yaml'),
                  thirdparty=str(ROOT/'thirdparty'), worker_python=worker,
                  sam3_checkpoint=str(args.tool_weights.resolve()/'sam3.pt'),
                  model_path=str(args.model.resolve()), questions=str(args.questions.resolve()),
                  question_timeout_seconds=args.timeout, concurrency=1)
    destination = ROOT/'config/evaluation.json'
    destination.write_text(json.dumps(config, indent=2)+'\n')
    print(destination)


if __name__ == '__main__':
    main()
