#!/usr/bin/env python3
"""Clip local Ego4D full-scale videos into HanDyVQA inputs for API distillation.

Shares probing and verification functions with the existing downloader. No API calls,
downloads, or source deletion. Output questions.jsonl can go directly to
distill_handyvqa.py; per-clip records allow verified resume.
"""
import argparse
from collections import defaultdict
import fcntl
import math
from pathlib import Path
import re
import shutil

from ego4d_clipping import clip_window, encode_clip, probe
from task_data import atomic_text, digest, dumps, file_hash, loads, read, write

QUESTION_TYPES = ("state", "process", "location", "parts")
SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")


def select_questions(path, split="train", categories=QUESTION_TYPES, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    rows, seen = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = loads(line)
        splits = {row[k] for k in ("split", "optional_split", "org_split") if row.get(k)}
        if len(splits) > 1:
            raise ValueError(f"Line {number}: conflicting split labels")
        if splits != {split} or row.get("question_type") not in categories:
            continue
        for key in ("question_id", "question_type", "video_id"):
            if not isinstance(row.get(key), str) or not SAFE_ID.fullmatch(row[key]):
                raise ValueError(f"Line {number}: invalid {key}")
        if row["question_id"] in seen:
            raise ValueError(f"Line {number}: duplicate question_id")
        seen.add(row["question_id"])
        timestamp = row.get("time")
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError(f"Line {number}: time must be finite, nonnegative seconds")
        options, answers = row.get("options"), row.get("answer_idx")
        if (not isinstance(row.get("question"), str) or not row["question"].strip()
                or not isinstance(options, list) or len(options) < 2
                or any(not isinstance(s, str) or not s.strip() for s in options)
                or not isinstance(answers, list) or not answers
                or any(type(i) is not int or not 0 <= i < len(options) for i in answers)):
            raise ValueError(f"Line {number}: invalid question, options or answer_idx")
        rows.append({**row, "split": split})
    if not rows:
        raise ValueError(f"No {split} questions in the selected categories")
    return rows if limit is None else rows[:limit]


def prepare(questions, source_root, output, *, split="train", categories=QUESTION_TYPES,
            limit=None, half_window=2.5, height=480, crf=23, preset="medium",
            threads=2, dry_run=False):
    if not math.isfinite(half_window) or half_window <= 0:
        raise ValueError("half_window must be positive and finite")
    if height < 2 or height % 2 or threads < 1 or not 0 <= crf <= 51:
        raise ValueError("Use an even positive height, positive threads, and CRF 0..51")
    source_root, output = Path(source_root).resolve(), Path(output).resolve()
    rows = select_questions(questions, split, categories, limit)
    groups = defaultdict(list)
    for row in rows:
        groups[row["video_id"]].append(row)
    sources = {uid: source_root / f"{uid}.mp4" for uid in groups}
    missing = [str(p) for p in sources.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing full-scale Ego4D sources: " + ", ".join(missing[:10]))
    settings = {"half_window_seconds": half_window, "height": height, "fps": 30,
                "crf": crf, "preset": preset, "timing": "clamp-window-to-source-v1"}
    plan = {"questions_sha256": file_hash(questions), "split": split,
            "question_ids": [r["question_id"] for r in rows], "source_root": str(source_root),
            "settings": settings}
    summary = {"questions": len(rows), "sources": len(sources), "split": split,
               "manifest": str(output / "questions.jsonl"), "dry_run": dry_run}
    if dry_run:
        return summary
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Required executable is missing: {tool}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".clip.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another clipping process owns this output directory") from None
        plan_path = output / "clip_plan.json"
        if plan_path.exists() and read(plan_path) != plan:
            raise ValueError("Clipping inputs or settings changed; choose a new output directory")
        write(plan_path, plan)
        result, reused = {}, 0
        for uid, group in groups.items():
            source = sources[uid]
            source_hash = file_hash(source)
            stream, fmt = probe(source)
            duration = float(stream.get("duration") or fmt["duration"])
            width = max(2, int(height * int(stream["width"]) / int(stream["height"])))
            width += width % 2
            for row in group:
                qid = row["question_id"]
                if row["time"] >= duration:
                    raise ValueError(f"{qid}: annotation lies outside the source video")
                start, end = clip_window(row["time"], duration, half_window)
                destination = output / "videos" / row["question_type"] / f"{qid}.mp4"
                record_path = output / "records" / f"{qid}.json"
                identity = {"question": row, "source_sha256": source_hash, "settings": settings}
                signature = digest(identity)
                if destination.exists():
                    if not record_path.is_file():
                        raise ValueError(f"{qid}: existing clip has no validation record")
                    record = read(record_path)
                    if (record.get("signature") != signature
                            or record.get("sha256") != file_hash(destination)):
                        raise ValueError(f"{qid}: source, settings or clip changed; choose a new output directory")
                    reused += 1
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary, verified = encode_clip(source, destination, start, end, width,
                                                       height, crf, preset, threads)
                    try:
                        write(record_path, {"question_id": qid, "video_uid": uid,
                              "source_path": str(source), "source_sha256": source_hash,
                              "source_time": row["time"], "start_seconds": start,
                              "end_seconds": end, "settings": settings, "signature": signature,
                              "sha256": file_hash(temporary), **verified})
                        temporary.replace(destination)
                    finally:
                        temporary.unlink(missing_ok=True)
                result[qid] = {**row, "video_path": str(destination)}
        # Publish only after every selected clip was created or verified. Keep input order.
        atomic_text(output / "questions.jsonl",
                    "".join(dumps(result[r["question_id"]]) + "\n" for r in rows))
    return {**summary, "created": len(rows) - reused, "reused": reused}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path,
                        help="Directory of downloaded full-scale <video_uid>.mp4 files")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--categories", nargs="+", choices=QUESTION_TYPES, default=QUESTION_TYPES)
    parser.add_argument("--limit", type=int, help="First N selected questions, including completed clips")
    parser.add_argument("--half-window", type=float, default=2.5)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--preset", choices=("ultrafast", "superfast", "veryfast", "faster", "fast",
                                           "medium", "slow", "slower", "veryslow"), default="medium")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true", help="Check metadata and source paths without writing files")
    args = parser.parse_args()
    print(dumps(prepare(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
