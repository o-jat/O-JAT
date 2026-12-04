#!/usr/bin/env python3
"""Evaluate LongQ/Qwen3-VL-8B-VQA-SFT-RL or LongQ/Qwen3-VL-8B-VQA-SFT on the in-domain IPAD test split.

Python port of eval_indomain_ipad.sh. All knobs that the shell script read from
environment variables are exposed both as environment variables (for drop-in
compatibility) and as command line arguments. Command line arguments take
precedence over environment variables.

Run from anywhere, e.g.:
    PROJECT_DIR=/path/to/VAD-RL-main/TubeletGraph \\
    VQA_DATA=/path/to/IPAD_VQA.jsonl \\
    python eval_indomain_ipad.py

or:
    python eval_indomain_ipad.py \\
        --project-dir /path/to/VAD-RL-main/TubeletGraph \\
        --vqa-data /path/to/IPAD_VQA.jsonl
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def env_default(name: str, default: str = "") -> str:
    """Return the environment variable value or a fallback default."""
    return os.environ.get(name, default)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate Qwen3-VL VQA model on the in-domain IPAD test split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--project-dir", default=env_default("PROJECT_DIR", os.getcwd()))
    p.add_argument("--vqa-data", default=env_default("VQA_DATA"))
    p.add_argument("--config", default=env_default("CONFIG"))
    p.add_argument("--model-id", default=env_default("MODEL_ID", "LongQ/Qwen3-VL-8B-VQA-SFT-RL"))
    p.add_argument("--tool-model-id", default=env_default("TOOL_MODEL_ID"))
    p.add_argument("--hf-token", default=env_default("HF_TOKEN"))
    p.add_argument("--split", default=env_default("SPLIT", "test"))
    p.add_argument("--sample-interval", default=env_default("SAMPLE_INTERVAL", "25"))
    p.add_argument("--max-turns", default=env_default("MAX_TURNS", "7"))
    p.add_argument("--max-image-size", default=env_default("MAX_IMAGE_SIZE", "512"))
    p.add_argument("--num-workers", default=env_default("NUM_WORKERS", "1"))
    p.add_argument("--vlm-tool-model", default=env_default("VLM_TOOL_MODEL", "qwen"))
    p.add_argument("--subset", default=env_default("SUBSET"))
    p.add_argument("--output-root", default=env_default("OUTPUT_ROOT", "/work/nvme/bgiv/qilong"))
    p.add_argument("--run-name", default=env_default("RUN_NAME"))
    p.add_argument("--results-dir", default=env_default("RESULTS_DIR"))
    p.add_argument("--force", default=env_default("FORCE", "0"))
    p.add_argument("--patch-source", default=env_default("PATCH_SOURCE", "1"))
    p.add_argument("--patch-qwen-manager", default=env_default("PATCH_QWEN_MANAGER", "1"))
    return p.parse_args()


def report_path_for(video_path: str, stage3: Path) -> Path:
    """Replicate inference.py's stage3 report path layout for an IPAD video."""
    p = Path(video_path)
    parts = p.parts
    for marker in ("IPAD", "IPAD_dataset"):
        if marker in parts:
            idx = parts.index(marker)
            rel = Path(*parts[idx:])
            return stage3 / rel.parent / f"{rel.name}_report.json"
    if p.is_absolute():
        p = Path(*p.parts[1:]) if len(p.parts) > 1 else Path(".")
    return stage3 / p.parent / f"{p.name}_report.json"


def vqa_key(video_path: str) -> str:
    """Build the canonical report key used for the clean eval folder."""
    norm = video_path.replace("\\", "/")
    segment = None
    for anchor in ("IPAD_dataset/",):
        idx = norm.find(anchor)
        if idx != -1:
            segment = norm[idx + len(anchor):]
            break
    if segment is None:
        segment = norm.lstrip("/")
    if "." in segment.rsplit("/", 1)[-1]:
        segment = segment.rsplit(".", 1)[0]
    return segment.replace("/", "_")


def patch_inference(project_dir: Path, output_root: str) -> None:
    """Point inference.py output roots at OUTPUT_ROOT so runs stay isolated."""
    p = project_dir / "inference.py"
    bak = p.with_suffix(p.suffix + ".bak.eval")
    if not bak.exists():
        bak.write_text(p.read_text())
    txt = p.read_text()
    repls = {
        r'STAGE1_ROOT\s*=\s*Path\("[^"]+"\)': f'STAGE1_ROOT   = Path("{output_root}/stage1")',
        r'STAGE2_ROOT\s*=\s*Path\("[^"]+"\)': f'STAGE2_ROOT   = Path("{output_root}/stage2")',
        r'STAGE3_ROOT\s*=\s*Path\("[^"]+"\)': f'STAGE3_ROOT   = Path("{output_root}/stage3")',
        r'CHAT_LOG_ROOT\s*=\s*Path\("[^"]+"\)': f'CHAT_LOG_ROOT = Path("{output_root}/chat_log")',
    }
    for pat, rep in repls.items():
        txt, n = re.subn(pat, rep, txt)
        if n == 0:
            print(f"WARNING: did not patch pattern: {pat}")
    p.write_text(txt)


def patch_quick_run(project_dir: Path) -> None:
    """Add an ignored --vlm_model argument to quick_run.py for compatibility."""
    p = project_dir / "quick_run.py"
    if "--vlm_model" in p.read_text():
        return
    print("[patch] Adding ignored --vlm_model argument to quick_run.py")
    bak = p.with_suffix(p.suffix + ".bak.eval")
    if not bak.exists():
        bak.write_text(p.read_text())
    txt = p.read_text()
    needle = '    parser.add_argument("--method", default="Ours")\n'
    insert = needle + '    parser.add_argument("--vlm_model", default="qwen")  # accepted for inference.py compatibility\n'
    if needle in txt:
        txt = txt.replace(needle, insert)
    else:
        print("WARNING: could not locate --method line in quick_run.py")
    p.write_text(txt)


def patch_qwen_manager(project_dir: Path, tool_model_id: str) -> None:
    """Set qwen_manager.py's tool model id to the requested model."""
    print(f"[patch] Setting qwen_manager.py tool model to: {tool_model_id}")
    p = project_dir / "qwen_manager.py"
    bak = p.with_suffix(p.suffix + ".bak.eval")
    if not bak.exists():
        bak.write_text(p.read_text())
    txt = p.read_text()
    txt, n = re.subn(
        r'_model_id\s*=\s*["\'][^"\']+["\']',
        f'_model_id = "{tool_model_id}"',
        txt,
        count=1,
    )
    if n == 0:
        print("WARNING: could not patch qwen_manager.py _model_id")
    p.write_text(txt)


def clean_existing_reports(vqa_path: Path, stage3: Path, split: str) -> None:
    """Remove previously generated reports for this split so they aren't reused."""
    print(f"[clean] Removing existing expected reports for split={split} under {stage3}")
    n = 0
    for line in vqa_path.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("split") != split:
            continue
        rp = report_path_for(e.get("video_path", ""), stage3)
        if rp.exists():
            rp.unlink()
            n += 1
    print(f"Deleted {n} existing report(s).")


def collect_reports(vqa_path: Path, stage3: Path, out: Path, split: str) -> None:
    """Build a clean folder containing only this split's expected reports."""
    expected = []
    for line in vqa_path.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("split") != split:
            continue
        vp = e.get("video_path", "")
        expected.append((vqa_key(vp), report_path_for(vp, stage3)))

    copied = 0
    missing = []
    for key, rp in expected:
        src = rp
        if not src.exists():
            for cand in stage3.rglob("*_report.json"):
                try:
                    data = json.loads(cand.read_text())
                except Exception:
                    continue
                if (data.get("video_name") or data.get("prediction_name")) == key:
                    src = cand
                    break
        if not src.exists():
            missing.append(key)
            continue
        dst = out / f"{key}_report.json"
        shutil.copy2(src, dst)
        copied += 1

    print(f"Expected split entries: {len(expected)}")
    print(f"Copied reports: {copied}")
    print(f"Missing reports: {len(missing)}")
    if missing:
        (out / "missing_reports.txt").write_text("\n".join(missing) + "\n")
        print(f"Missing list saved to: {out / 'missing_reports.txt'}")


def main() -> int:
    args = parse_args()

    project_dir = Path(args.project_dir).resolve()
    vqa_data = args.vqa_data
    config = args.config or str(project_dir / "configs" / "default.yaml")
    model_id = args.model_id
    tool_model_id = args.tool_model_id or model_id
    hf_token = args.hf_token
    split = args.split
    output_root = args.output_root
    stage3_root = Path(output_root) / "stage3"
    run_name = args.run_name or f"ipad_{split}_rl"
    results_dir = Path(args.results_dir) if args.results_dir else project_dir / "eval_results" / run_name
    eval_report_dir = results_dir / "reports_for_eval"
    metrics_out = results_dir / f"metrics_ipad_{split}.txt"
    force = args.force == "1"
    patch_source = args.patch_source == "1"
    patch_qwen = args.patch_qwen_manager == "1"

    # Validation.
    if not vqa_data:
        print(
            f"ERROR: VQA_DATA is required. Example: VQA_DATA=/path/to/IPAD_VQA.jsonl python {sys.argv[0]}",
            file=sys.stderr,
        )
        return 1
    if not project_dir.is_dir():
        print(f"ERROR: PROJECT_DIR not found: {project_dir}", file=sys.stderr)
        return 1
    if not Path(vqa_data).is_file():
        print(f"ERROR: VQA_DATA not found: {vqa_data}", file=sys.stderr)
        return 1
    if not Path(config).is_file():
        print(f"ERROR: CONFIG not found: {config}", file=sys.stderr)
        return 1

    results_dir.mkdir(parents=True, exist_ok=True)
    eval_report_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("stage1", "stage2", "stage3", "chat_log"):
        (Path(output_root) / sub).mkdir(parents=True, exist_ok=True)

    os.chdir(project_dir)

    if patch_source:
        print(f"[patch] Setting inference.py output roots to: {output_root}")
        patch_inference(project_dir, output_root)
        patch_quick_run(project_dir)

    if patch_qwen and args.vlm_tool_model == "qwen":
        patch_qwen_manager(project_dir, tool_model_id)

    if force:
        clean_existing_reports(Path(vqa_data), stage3_root, split)

    # Run agentic inference.
    print(f"[run] Inference on IPAD split={split} with model={model_id}")
    cmd = [
        sys.executable, "inference.py",
        "--vqa_data", vqa_data,
        "--config", config,
        "--model_id", model_id,
        "--tool_model_id", tool_model_id,
        "--split", split,
        "--sample_interval", str(args.sample_interval),
        "--max_image_size", str(args.max_image_size),
        "--max_turns", str(args.max_turns),
        "--num_workers", str(args.num_workers),
        "--vlm_tool_model", args.vlm_tool_model,
        "--output_file", str(results_dir / "inference_results.jsonl"),
        "--base_dir", str(project_dir),
        "-v",
    ]
    if hf_token:
        cmd += ["--hf_token", hf_token]
    if args.subset:
        cmd += ["--subset", args.subset]

    command_str = subprocess.list2cmdline(cmd)
    (results_dir / "inference_command.txt").write_text(command_str)
    print(command_str)
    subprocess.run(cmd, check=True)

    # Build a clean report folder containing only this split's expected reports.
    print(f"[collect] Building clean eval report directory: {eval_report_dir}")
    if eval_report_dir.exists():
        shutil.rmtree(eval_report_dir)
    eval_report_dir.mkdir(parents=True, exist_ok=True)
    collect_reports(Path(vqa_data), stage3_root, eval_report_dir, split)

    # Compute metrics.
    print("[eval] Running eval_general.py")
    eval_cmd = [
        sys.executable, "eval_general.py",
        "--dataset", "ipad",
        "--vqa", vqa_data,
        "--reports", str(eval_report_dir),
    ]
    completed = subprocess.run(eval_cmd, check=True, capture_output=True, text=True)
    sys.stdout.write(completed.stdout)
    if completed.stderr:
        sys.stderr.write(completed.stderr)
    metrics_out.write_text(completed.stdout)

    print(f"[done] Metrics saved to: {metrics_out}")
    print(f"[done] Clean reports used for eval: {eval_report_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
