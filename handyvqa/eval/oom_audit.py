"""Per-clip CUDA OOM recovery for the stock Qwen evaluation."""
import gc
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from task_data import read, write

# Retry limits apply only to the interrupted clip. Dimensions are pixel lengths.
PROFILES = (
    {"level": 0},
    {"level": 1, "crop_short": 640, "crop_long": 960, "tracking_fps_cap": 2,
     "image_long_edge": 512, "controller_frames": 8, "mlp_chunk": 1024},
    {"level": 2, "crop_short": 400, "crop_long": 640, "tracking_fps_cap": 1,
     "image_long_edge": 320, "controller_frames": 4, "mlp_chunk": 512},
)


class CudaOOM(RuntimeError):
    pass


def is_cuda_oom(exc):
    return (isinstance(exc, CudaOOM) or getattr(exc, "code", None) == "cuda_oom"
            or isinstance(exc, RuntimeError) and "cuda out of memory" in str(exc).lower())


def note_oom(exc, stage):
    marker = os.environ.get("OVAD_OOM_MARKER")
    if marker and is_cuda_oom(exc):
        write(marker, {"stage": stage, "error": str(exc)[:1600]})
        return True
    return False


def run_native(cmd, cwd, env):
    # The native wrappers replace the original exit code. Inspect stderr from this
    # invocation only, and require a failed process with a CUDA allocator exception.
    oom = None
    with subprocess.Popen(cmd, cwd=cwd, env=env, stderr=subprocess.PIPE, text=True,
                          errors="replace") as proc:
        for line in proc.stderr:
            sys.stderr.write(line)
            if re.match(r"^(?:torch(?:\.cuda)?\.OutOfMemoryError|RuntimeError): CUDA out of memory\b", line, re.I):
                oom = line.strip()
        code = proc.wait()
    if code and oom:
        exc = CudaOOM(oom)
        note_oom(exc, "native tracking")
        raise exc
    return code == 0


def with_oom_recovery(directory, signature, trace, evaluate):
    audit_path = directory / "oom_audit.json"
    audit = read(audit_path) if audit_path.exists() else {"signature": signature, "failures": []}
    if audit["signature"] != signature:
        raise ValueError("OOM audit belongs to a different evaluation")
    for profile in PROFILES[len(audit["failures"]):]:
        level = profile["level"]
        attempt = directory / "oom_attempts" / str(level)
        marker = attempt / "oom.json"
        previous = os.environ.get("OVAD_OOM_MARKER")
        os.environ["OVAD_OOM_MARKER"] = str(marker)
        trace.clear()
        try:
            if not marker.exists():
                try:
                    result = evaluate(attempt, profile)
                except Exception as exc:
                    if not marker.exists() and not note_oom(exc, os.environ.get("OVAD_TASK_STAGE", "evaluation")):
                        raise
                if not marker.exists():
                    if level:
                        audit.update(final_status=result["status"], final_profile=profile)
                        write(audit_path, audit)
                    return {**result, "oom_retry_level": level}
                write(attempt / "trace.json", trace)
        finally:
            if previous is None:
                os.environ.pop("OVAD_OOM_MARKER", None)
            else:
                os.environ["OVAD_OOM_MARKER"] = previous
        failure = {**read(marker), "profile": profile, "time": time.time()}
        audit["failures"].append(failure)
        write(audit_path, audit)
        print(f"[CUDA OOM] {directory.name} level {level}: {failure['stage']}", flush=True)
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        if level + 1 < len(PROFILES):
            print(f"[OOM retry] {directory.name}: {PROFILES[level + 1]}", flush=True)
    audit["final_status"] = "oom_exhausted"
    write(audit_path, audit)
    return {"status": "oom_exhausted", "oom_retry_level": len(PROFILES) - 1}
