"""Use committed optimizer checkpoints as evidence for a training handoff."""
import importlib.util
import json
from pathlib import Path

from common import D


def successful_training_job(job, minimum_steps=5, root=None):
    root = Path(root) if root is not None else D
    output = root/'training/rl'
    folders = list(output.glob('checkpoint-*'))
    if not folders:
        return False
    spec = importlib.util.spec_from_file_location('handoff_checkpoint_validation',
        root/'training-code/gu_sft/rl_checkpoint.py')
    checkpoint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checkpoint)
    for folder in folders:
        try:
            marker = json.loads((folder/checkpoint.COMPLETE_MARKER).read_text())
            if (str(marker.get('job_id')) == str(job)
                    and int(marker['step']) >= minimum_steps
                    and checkpoint.is_complete_checkpoint(folder)):
                return True
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return False
