#!/usr/bin/env python3
"""Select fresh/resume/done for sequential four-hour RL allocations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gu_sft.rl_checkpoint import latest_complete_checkpoint
from scripts.rl_queue_race import guard

MARKER = "rl_training_complete.json"


def validate_export(folder):
    final = folder / "final"
    index = json.loads((final / "model.safetensors.index.json").read_text())
    required = set(index["weight_map"].values()) | {"config.json", "tokenizer_config.json",
                                                   "preprocessor_config.json", "gu_sft_config.json"}
    if not index["weight_map"] or any(not (final / name).is_file() or
                                       (final / name).stat().st_size == 0 for name in required):
        raise ValueError("Final model export is incomplete")


def run_digest(folder):
    return hashlib.sha256((folder / "rl_run.json").read_bytes()).hexdigest()


def chunk_mode(folder):
    folder = Path(folder)
    if (folder / MARKER).is_file():
        marker = json.loads((folder / MARKER).read_text())
        if marker["manifest_sha256"] != run_digest(folder):
            raise ValueError("Completion marker does not match the run manifest")
        validate_export(folder)
        return "done"
    if not folder.exists() or not any(folder.iterdir()):
        return "fresh"
    if (folder / "rl_run.json").is_file() and latest_complete_checkpoint(folder):
        return "resume"
    raise ValueError("Nonempty run has no complete checkpoint; refusing to restart or overwrite it")


def check_previous(job_id):
    if not job_id:
        return
    # afterany also releases successors after failures. Continue only after a
    # successful allocation or its expected wall-time expiry.
    for attempt in range(6):
        result = subprocess.run(["sacct", "-X", "-n", "-P", "-j", job_id,
                                 "--format=JobIDRaw,State"], check=True, capture_output=True, text=True)
        states = [line.split("|")[1].split()[0] for line in result.stdout.splitlines()
                  if line.split("|")[0] == job_id]
        state = states[0] if states else ""
        if state in ("COMPLETED", "TIMEOUT"):
            return
        if state and state not in ("RUNNING", "COMPLETING", "PENDING"):
            raise ValueError(f"Previous allocation {job_id} ended as {state}; manual review required")
        if attempt < 5:
            time.sleep(2)
    raise ValueError(f"Cannot verify final status of previous allocation {job_id}")


def mark_done(folder):
    folder = Path(folder)
    validate_export(folder)
    data = dict(manifest_sha256=run_digest(folder), job_id=os.environ.get("SLURM_JOB_ID"))
    temporary = folder / (MARKER + ".tmp")
    with temporary.open("w") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, folder / MARKER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--previous-job", default="")
    parser.add_argument("--mark-done", action="store_true")
    args = parser.parse_args()
    if args.mark_done:
        mark_done(args.directory)
    else:
        # Existing queued batch scripts invoke this live helper at startup.
        # The registry sits beside the run, keeping a fresh output empty.
        if not guard(args.directory, os.environ.get("SLURM_JOB_ID", "")):
            print("done")
            return
        check_previous(args.previous_job)
        print(chunk_mode(args.directory))


if __name__ == "__main__":
    main()
