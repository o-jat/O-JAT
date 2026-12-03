"""Run the released agent on one video or the full PhysAD test split."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from data_utils import read_jsonl, write_jsonl

ORCHESTRATOR_MODEL_ID = "QiLong26/Qwen3-VL-8B-VQA-SFT-RL-v3"
TRACK_ADAPTER_ID = "QiLong26/Qwen3-VL-32B-stage2-SFT-adapter"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vqa", default="data/PhysAD_VQA.jsonl")
    parser.add_argument("--output", default="outputs/test")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--orchestrator-model-id", default=ORCHESTRATOR_MODEL_ID)
    parser.add_argument("--track-adapter", default=TRACK_ADAPTER_ID)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_jsonl(args.vqa) if r.get("split") == "test"]
    if not rows:
        raise ValueError("No test videos found")
    if args.quick:
        rows = rows[:1]
    for row in rows:
        row["video_path"] = str(Path(row["video_path"]).resolve())
    selected = output / "selected.jsonl"
    write_jsonl(selected, rows)
    frames = output / "frames.jsonl"
    env = dict(
        os.environ,
        SCRATCH_BASE=str(output),
        SEGMENT_ROOT=str(output / "segment"),
        TRACK_ROOT=str(output / "track"),
        ORCHESTRATOR_ROOT=str(output / "reports"),
        CHAT_LOG_ROOT=str(output / "chat_log"),
        TOOL_CACHE_ROOT=str(output / "tool_cache"),
    )

    def run(script, *flags):
        subprocess.run(
            [sys.executable, "-B", str(base / script), *map(str, flags)],
            env=env,
            cwd=base,
            check=True,
        )

    run(
        "prep_physad_frames.py",
        "--vqa",
        selected,
        "--out_root",
        output / "frames",
        "--out_jsonl",
        frames,
        "--per_class",
        0,
    )
    run(
        "inference.py",
        "--vqa_data",
        frames,
        "--orchestrator_model_id",
        args.orchestrator_model_id,
        "--track_adapter",
        args.track_adapter,
        "--max_turns",
        5,
        "--num_workers",
        1,
        "--tool_cache",
        "off",
        "--output_file",
        output / "answers.jsonl",
    )
    reports = list((output / "reports").rglob("*_report.json"))
    if len(reports) != len(rows):
        raise RuntimeError(f"Expected {len(rows)} reports, found {len(reports)}")
    run(
        "eval_general.py",
        "--dataset",
        "physad",
        "--vqa",
        selected,
        "--reports",
        output / "reports",
    )


if __name__ == "__main__":
    main()
