#!/usr/bin/env python3
"""Supervise one torchrun command; never restart workers or limit healthy training."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil


FATAL = (
    "Watchdog caught collective operation timeout",
    "Process group watchdog thread terminated",
    "watchdog got stuck",
    "Traceback (most recent call last):",
    "Fatal Python error:",
    "terminate called after throwing",
    "CUDA error:",
    "CUDA warning: an illegal memory access",
    "failed (exitcode:",
    "closing signal SIGTERM",
    "closing signal SIGKILL",
)


class FatalLogs:
    def __init__(self, directory):
        self.directory = directory
        self.positions = {}
        self.tails = {}

    def poll(self):
        for path in self.directory.glob("workers/**/error.json"):
            if path.stat().st_size:
                return f"Worker exception recorded in {path}"
        paths = list(self.directory.glob("workers/**/stderr.log"))
        launcher_error = self.directory / "launcher.stderr.log"
        if launcher_error.exists():
            paths.append(launcher_error)
        for path in paths:
            with path.open("rb") as stream:
                stream.seek(self.positions.get(path, 0))
                while data := stream.read(1024 * 1024):
                    text = self.tails.get(path, "") + data.decode(errors="replace")
                    self.positions[path] = stream.tell()
                    self.tails[path] = text[-512:]
                    for pattern in FATAL:
                        if pattern in text:
                            return f"{path}: {pattern}"
        return None


def signal_group(group, sig):
    try:
        os.killpg(group, sig)
    except ProcessLookupError:
        pass


class WorkerTree:
    """Track descendants even if torchrun exits and they become orphaned.

    Torchrun creates a separate session for each worker, so killing only the
    launcher's process group does not reliably terminate both GPU workers.
    psutil Process identities protect against PID reuse during cleanup.
    """

    def __init__(self, pid):
        self.root = pid
        self.members = {}
        self.refresh()

    def refresh(self):
        try:
            root = psutil.Process(self.root)
            for process in [root, *root.children(recursive=True)]:
                process.create_time()
                self.members.setdefault(process.pid, process)
        except psutil.NoSuchProcess:
            pass

    def living(self):
        self.refresh()
        result = []
        for process in self.members.values():
            try:
                if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                    result.append(process)
            except psutil.NoSuchProcess:
                pass
        return result

    def signal(self, sig):
        groups = set()
        for process in self.living():
            try:
                group = os.getpgid(process.pid)
                if group != os.getpgrp():
                    groups.add(group)
            except ProcessLookupError:
                pass
        for group in groups:
            signal_group(group, sig)


def stop_workers(process, logs, workers):
    workers.signal(signal.SIGTERM)
    until = time.monotonic() + 5
    while time.monotonic() < until:
        process.poll()  # Reap the launcher if it has exited.
        if not workers.living():
            return
        time.sleep(0.25)
    workers.signal(signal.SIGKILL)
    until = time.monotonic() + 5
    while time.monotonic() < until:
        process.poll()
        if not workers.living():
            return
        time.sleep(0.25)
    # A driver/kernel hang may ignore even SIGKILL. Ask Slurm to release this
    # allocation; it can drain the node if kernel-stuck processes persist.
    job = os.environ.get("SLURM_JOB_ID", "")
    message = f"Workers survived SIGKILL; requesting Slurm termination of job {job}"
    print(message, file=sys.stderr, flush=True)
    (logs / "cleanup-escalation.txt").write_text(message + "\n")
    if job.isdigit():
        try:
            subprocess.run(["scancel", job],
                           timeout=10, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Slurm cleanup request failed: {exc}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A torchrun command is required")
    args.logs.mkdir(parents=True, exist_ok=True)
    received = []
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda signum, frame: received.append(signum))
    # Also retain/watch the agent's stderr: a worker killed by a signal may
    # produce no Python error.json or traceback in its own log.
    with (args.logs / "launcher.stdout.log").open("ab", buffering=0) as out, \
            (args.logs / "launcher.stderr.log").open("ab", buffering=0) as err:
        process = subprocess.Popen(command, start_new_session=True, stdout=out, stderr=err)
    print(f"RL torchrun pid={process.pid}; launcher and per-rank logs: {args.logs}", flush=True)
    workers = WorkerTree(process.pid)
    watcher = FatalLogs(args.logs)
    normal = False
    try:
        while True:
            workers.refresh()
            fatal = watcher.poll()
            result = process.poll()
            if received:
                fatal = f"Supervisor received signal {received[0]}"
            if fatal or result is not None:
                if not fatal and result == 0:
                    normal = True
                    return 0
                reason = fatal or f"torchrun exited with status {result}"
                (args.logs / "fatal.json").write_text(json.dumps(
                    dict(reason=reason, time=time.time(), launcher_pid=process.pid,
                         launcher_returncode=result), indent=2) + "\n")
                print(f"RL fatal error: {reason}; no retry", file=sys.stderr, flush=True)
                if fatal and not received:
                    # Allow NCCL's configured 10-second dump window to finish.
                    until = time.monotonic() + 15
                    while time.monotonic() < until and not received:
                        time.sleep(0.25)
                return result if result is not None and 0 < result < 256 else 1
            time.sleep(2)
    finally:
        if not normal:
            stop_workers(process, args.logs, workers)


if __name__ == "__main__":
    sys.exit(main())
