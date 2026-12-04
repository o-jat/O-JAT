#!/usr/bin/env python3
"""Retry a completed RL model upload without starting training or inference."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gu_sft.rl_publish import publish_final_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-dir', type=Path, required=True)
    parser.add_argument('--repo-id', default='Joshkn/Handyvqa-Qwen-8B-RL')
    args = parser.parse_args()
    print(json.dumps(publish_final_model(args.final_dir, args.repo_id), indent=2))


if __name__ == '__main__':
    main()
