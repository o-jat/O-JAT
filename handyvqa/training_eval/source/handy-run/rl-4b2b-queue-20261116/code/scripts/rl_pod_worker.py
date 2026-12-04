#!/usr/bin/env python3
"""Select this training rank's judge replica, then run the normal RL entrypoint."""
import sys
import os

# Resolve installed dependencies before querying the remote source tree.
_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:] = [p for p in sys.path if p and p not in {_repo, _repo + '/scripts', _repo + '/training'}]
sys.path.append(_repo)

import json
from pathlib import Path
import runpy


def main():
    states = os.environ.get('GU_RL_JUDGE_STATE_FILES')
    if states:
        files = json.loads(states)
        rank = int(os.environ.get('RANK', '0'))
        os.environ['GU_RL_JUDGE_STATE_FILE'] = files[rank % len(files)]
    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'training/rl.py'), run_name='__main__')


if __name__ == '__main__':
    main()
