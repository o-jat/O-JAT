#!/usr/bin/env python3
"""Direct GPT-4o HanDyVQA validation: prepare, smoke, approve-smoke, run, score.

No labels enter requests. Paid requests are journaled and never automatically
retried. Smoke predictions are reused; an uncertain request requires inspection.
"""
import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from task_data import atomic_text, digest, file_hash, loads, read, write

SYSTEM = "You answer multiple-choice questions about videos using the supplied frames."
INSTRUCTION = (
    "Answer the multiple-choice question based on the video frames "
    "provided in chronological order. "
    "Select the best answer from the given options. "
    "Answer indices are zero-based. "
    "Return only <answer>{\"answer\":0}</answer>, "
    "where answer is an integer option index."
)
OUTPUT_FORMAT = "tagged_answer_only"
LEGACY_OUTPUT_FORMAT = "json_answer_evidence"
CATEGORIES = {"action", "process", "location", "state", "parts", "objects"}
MODEL = "gpt-4o"
FRAME_COUNT = 16
MAX_TOKENS = 200
RATES = {"input": 2.5, "cached_input": 1.25, "output": 10.0}


def rows_from(path):
    rows = [loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen = set()
    for row in rows:
        qid = row["question_id"]
        assert re.fullmatch(r"[A-Za-z0-9_-]+", qid) and qid not in seen, qid
        seen.add(qid)
        assert row["question_type"] in CATEGORIES and row["optional_split"] == "val"
        assert isinstance(row["question"], str) and row["question"].strip()
        assert len(row["options"]) >= 2 and all(isinstance(x, str) and x.strip() for x in row["options"])
        assert row["answer_idx"] and all(type(x) is int and 0 <= x < len(row["options"]) for x in row["answer_idx"])
    assert len(rows) == 545 and len(seen) == 545
    return rows


def public_question(row):
    # Explicit allowlist: labels, masks, narration and source metadata never cross the API boundary.
    return {"question": row["question"], "options": [
        {"index": i, "text": option} for i, option in enumerate(row["options"])]}


def parse_answer(raw, count, output_format=OUTPUT_FORMAT):
    if output_format == OUTPUT_FORMAT:
        match = re.fullmatch(r"\s*<answer>(.*?)</answer>\s*", raw, re.S) if isinstance(raw, str) else None
        if not match:
            raise ValueError("Expected only <answer>{\"answer\": integer}</answer>")
        value = loads(match[1])
        fields = {"answer"}
    elif output_format == LEGACY_OUTPUT_FORMAT:
        value = loads(raw)
        fields = {"answer", "evidence"}
    else:
        raise ValueError(f"Unknown output format: {output_format}")
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("Unexpected answer fields")
    if type(value["answer"]) is not int or not 0 <= value["answer"] < count:
        raise ValueError("Invalid zero-based option index")
    if output_format == LEGACY_OUTPUT_FORMAT and (
            not isinstance(value["evidence"], str) or not value["evidence"].strip()):
        raise ValueError("Missing visual evidence summary")
    return value


def cost(usage):
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return ((usage["prompt_tokens"] - cached) * RATES["input"]
            + cached * RATES["cached_input"] + usage["completion_tokens"] * RATES["output"]) / 1e6


def extract(row, source, out):
    import cv2
    import numpy as np
    from PIL import Image
    qid = row["question_id"]
    video = source / "videos" / row["question_type"] / (qid + ".mp4")
    record = read(source / "records" / (qid + ".json"))
    assert record["video_uid"] == row["video_id"] and record["source_time"] == row["time"]
    assert file_hash(video) == record["sha256"], f"Clip hash mismatch: {qid}"
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert math.isfinite(fps) and fps > 0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    assert len(frames) == record["frames"] and len(frames) >= FRAME_COUNT, qid
    assert abs(len(frames) / fps - record["duration_seconds"]) < 0.15, qid
    indices = np.linspace(0, len(frames) - 1, FRAME_COUNT).round().astype(int).tolist()
    assert len(set(indices)) == FRAME_COUNT
    dest = out / "frames" / qid
    dest.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, index in enumerate(indices):
        frame = frames[index]
        h, w = frame.shape[:2]
        assert (w, h) == (record["width"], record["height"])
        # Preserve the downloaded clip resolution (maximum 854 x 480).
        path = dest / f"{i:02d}.jpg"
        assert cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        with Image.open(path) as im:
            im.verify()
        entries.append({"path": str(path.relative_to(out)), "source_frame": index,
                        "seconds": index / fps, "sha256": file_hash(path),
                        "width": w, "height": h, "pixel_std": float(frame.std())})
    assert max(e["pixel_std"] for e in entries) > 1, f"Blank clip: {qid}"
    return {"question_id": qid, "question_type": row["question_type"],
            "clip_sha256": record["sha256"], "frames": entries, "decoded_frames": len(frames)}


def prepare(rows, source, out, metadata):
    assert not (out / "responses").exists(), "Do not re-prepare a run with paid responses"
    started = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        manifests = list(pool.map(lambda r: extract(r, source, out), rows))
    # Deliberately conservative UTF-8 byte bound for text tokens, plus image tiles.
    estimates = []
    for row, manifest in zip(rows, manifests):
        image_tokens = sum(85 + 170 * math.ceil(e["width"] / 512) * math.ceil(e["height"] / 512)
                           for e in manifest["frames"])
        text_bound = len((SYSTEM + INSTRUCTION + json.dumps(public_question(row))).encode()) + 1200
        estimates.append((image_tokens + text_bound) * RATES["input"] / 1e6 + MAX_TOKENS * RATES["output"] / 1e6)
    config = {"model": MODEL, "frames_per_clip": FRAME_COUNT, "image_detail": "high",
              "jpeg_quality": 85, "temperature": 0, "max_tokens": MAX_TOKENS,
              "system": SYSTEM, "instruction": INSTRUCTION, "output_format": OUTPUT_FORMAT,
              "rates_usd_per_million": RATES,
              "metadata_sha256": file_hash(metadata), "script_sha256": file_hash(Path(__file__)),
              "scoring": "one predicted index belongs to answer_idx; no label-based retries",
              "automatic_api_retries": 0, "total": len(rows)}
    write(out / "config.json", config)
    write(out / "manifest.json", manifests)
    report = {"status": "passed", "samples": len(rows), "frames": FRAME_COUNT * len(rows),
              "categories": dict(Counter(r["question_type"] for r in rows)),
              "multiple_accepted_answers": sum(len(r["answer_idx"]) > 1 for r in rows),
              "estimated_conservative_max_usd": sum(estimates),
              "per_sample_max_usd": dict(zip((r["question_id"] for r in rows), estimates)),
              "config_signature": digest(config), "manifest_signature": digest(manifests),
              "elapsed_seconds": time.time() - started}
    write(out / "preflight.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "per_sample_max_usd"}), flush=True)


def messages_for(row, manifest, out, config=None):
    instruction = config["instruction"] if config is not None else INSTRUCTION
    system = config["system"] if config is not None else SYSTEM
    blocks = [{"type": "text", "text": instruction + "\n" + json.dumps(public_question(row), ensure_ascii=False)}]
    for entry in manifest["frames"]:
        path = out / entry["path"]
        assert file_hash(path) == entry["sha256"], "Cached frame changed"
        blocks.append({"type": "text", "text": f"Frame at {entry['seconds']:.3f} seconds:"})
        blocks.append({"type": "image_url", "image_url": {"detail": "high",
            "url": "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()}})
    return [{"role": "system", "content": system}, {"role": "user", "content": blocks}]


def request_for(row, manifest, out, config=None):
    if config is None:
        config = {"model": MODEL, "temperature": 0, "max_tokens": MAX_TOKENS,
                  "system": SYSTEM, "instruction": INSTRUCTION, "output_format": OUTPUT_FORMAT}
    request = {"model": config["model"], "messages": messages_for(row, manifest, out, config),
               "temperature": config["temperature"], "max_tokens": config["max_tokens"]}
    output_format = config.get("output_format", LEGACY_OUTPUT_FORMAT)
    if output_format == LEGACY_OUTPUT_FORMAT:
        request["response_format"] = {"type": "json_object"}
    elif output_format != OUTPUT_FORMAT:
        raise ValueError(f"Unknown output format: {output_format}")
    return request


def smoke_ids(rows):
    # Fixed before inspecting model responses; exercise every category and multi-answer scoring.
    result = []
    for category in sorted(CATEGORIES):
        candidates = [r for r in rows if r["question_type"] == category]
        selected = next((r for r in candidates if len(r["answer_idx"]) > 1), candidates[0])
        result.append(selected["question_id"])
    return result


def validate_saved(record, row, signature, output_format=OUTPUT_FORMAT):
    assert record["config_signature"] == signature and record["question_id"] == row["question_id"]
    response = record["response"]
    assert response["model"].startswith("gpt-4o") and "mini" not in response["model"]
    choice = response["choices"][0]
    assert choice["finish_reason"] == "stop" and not choice["message"].get("refusal")
    assert response["usage"]["prompt_tokens"] > 0 and response["usage"]["completion_tokens"] > 0
    return parse_answer(choice["message"]["content"], len(row["options"]), output_format)


def score(rows, out, signature):
    config = read(out / "config.json") if (out / "config.json").exists() else None
    output_format = config.get("output_format", LEGACY_OUTPUT_FORMAT) if config is not None else OUTPUT_FORMAT
    if config is not None:
        assert digest(config) == signature, "Scoring configuration does not match the saved run"
    results = []
    categories = defaultdict(lambda: {"total": 0, "completed": 0, "correct": 0})
    spent = 0.0
    tokens = Counter()
    for row in rows:
        cat = categories[row["question_type"]]
        cat["total"] += 1
        path = out / "responses" / (row["question_id"] + ".json")
        if not path.exists():
            continue
        saved = read(path)
        prediction = validate_saved(saved, row, signature, output_format)
        usage = saved["response"]["usage"]
        spent += cost(usage)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            tokens[key] += usage[key]
        correct = prediction["answer"] in row["answer_idx"]
        cat["completed"] += 1
        cat["correct"] += int(correct)
        results.append({"question_id": row["question_id"], "question_type": row["question_type"],
                        **prediction, "accepted_indices": row["answer_idx"], "correct": correct,
                        "model": saved["response"]["model"], "phase": saved["phase"]})
    for cat in categories.values():
        cat["accuracy_on_completed"] = cat["correct"] / cat["completed"] if cat["completed"] else None
    correct = sum(r["correct"] for r in results)
    summary = {"status": "complete" if len(results) == len(rows) else "incomplete",
               "total": len(rows), "completed": len(results), "correct": correct,
               "accuracy_on_completed": correct / len(results) if results else None,
               "accuracy": correct / len(rows) if len(results) == len(rows) else None,
               "by_category": dict(categories), "usage": dict(tokens), "estimated_cost_usd": spent,
               "cost_note": "Official standard token rates, with reported cached tokens discounted; not an invoice.",
               "config_signature": signature}
    write(out / "summary.json", summary)
    atomic_text(out / "predictions.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    return summary


def credentials():
    # Parse only known keys; do not execute a shell or print credentials.
    allowed = {"TEACHER_API_KEY", "TEACHER_BASE_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL"}
    env = {}
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            if key.strip() in allowed:
                env[key.strip()] = value.strip().strip("\"'")
    env.update({k: v for k, v in os.environ.items() if k in allowed})
    key = env.get("TEACHER_API_KEY") or env.get("OPENAI_API_KEY")
    endpoint = env.get("TEACHER_BASE_URL") or env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    assert key, "API key is missing"
    assert endpoint.rstrip("/") == "https://api.openai.com/v1", "Unexpected API endpoint"
    return key, endpoint


def run_requests(rows, out, signature, phase, budget, workers=1):
    from openai import OpenAI
    key, endpoint = credentials()
    client = OpenAI(api_key=key, base_url=endpoint, timeout=120, max_retries=0)
    config = read(out / "config.json") if (out / "config.json").exists() else None
    output_format = config.get("output_format", LEGACY_OUTPUT_FORMAT) if config is not None else OUTPUT_FORMAT
    manifests = {m["question_id"]: m for m in read(out / "manifest.json")}
    selected = smoke_ids(rows) if phase == "smoke" else [r["question_id"] for r in rows]
    preflight = read(out / "preflight.json")
    spent = score(rows, out, signature)["estimated_cost_usd"]
    pending = []
    for row in rows:
        qid = row["question_id"]
        if qid not in selected:
            continue
        response_path = out / "responses" / (qid + ".json")
        if response_path.exists():
            validate_saved(read(response_path), row, signature, output_format)
            continue
        journal = out / "requests" / (qid + ".json")
        assert not journal.exists(), f"Unresolved request {qid}; inspect before spending more credits"
        assert spent + preflight["per_sample_max_usd"][qid] <= budget, "Cost budget reached"
        pending.append(row)
    # Reserve the conservative cost of every pending request before any call.
    assert spent + sum(preflight["per_sample_max_usd"][r["question_id"]] for r in pending) <= budget, "Cost budget reached"

    def request_one(row):
        qid = row["question_id"]
        journal = out / "requests" / (qid + ".json")
        response_path = out / "responses" / (qid + ".json")
        request = request_for(row, manifests[qid], out, config)
        write(journal, {"question_id": qid, "phase": phase, "started_at": time.time(),
                        "request_signature": digest(request), "config_signature": signature,
                        "status": "started"})
        try:
            response = client.chat.completions.create(**request)
        except Exception as exc:
            error = {"question_id": qid, "error_type": type(exc).__name__,
                     "status_code": getattr(exc, "status_code", None),
                     "code": getattr(exc, "code", None), "automatic_retry": False}
            write(out / "errors" / (qid + ".json"), error)
            raise RuntimeError(json.dumps(error)) from None
        saved = {"question_id": qid, "phase": phase, "config_signature": signature,
                 "request_signature": digest(request), "response": response.model_dump(mode="json"),
                 "received_at": time.time()}
        # Persist the complete paid response before parsing or any further work.
        write(response_path, saved)
        validate_saved(saved, row, signature, output_format)
        return qid

    assert type(workers) is int and 1 <= workers <= 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(pending), workers):
            futures = [pool.submit(request_one, row) for row in pending[start:start + workers]]
            # Finish the current wave before scheduling more; preserve all paid responses on failure.
            errors = []
            completed = []
            for future in futures:
                try:
                    completed.append(future.result())
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]
            summary = score(rows, out, signature)
            spent = summary["estimated_cost_usd"]
            print(json.dumps({"completed": summary["completed"], "total": len(rows),
                              "question_ids": completed, "estimated_cost_usd": round(spent, 6)}), flush=True)
    if phase == "smoke":
        write(out / "smoke.json", {"status": "awaiting_visual_review", "question_ids": selected,
                                  "config_signature": signature, "estimated_cost_usd": spent})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "smoke", "approve-smoke", "run", "score"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/gpt4o_direct_answer_only_validation")
    parser.add_argument("--budget-usd", type=float, default=15.0)
    parser.add_argument("--review-note")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = ROOT / "handyvqa_validation_download"
    metadata = source / "metadata/validation.jsonl"
    rows = rows_from(metadata)
    if args.command == "prepare":
        prepare(rows, source, out, metadata)
        return
    config = read(out / "config.json")
    preflight = read(out / "preflight.json")
    signature = digest(config)
    assert signature == preflight["config_signature"]
    accepted_script = preflight.get("reviewed_script_sha256", config["script_sha256"])
    assert config["metadata_sha256"] == file_hash(metadata)
    assert digest(read(out / "manifest.json")) == preflight["manifest_signature"]
    if args.command != "score":
        assert accepted_script == file_hash(Path(__file__)), "Runner changed; review before reuse"
        assert config["instruction"] == INSTRUCTION and config["system"] == SYSTEM
        assert config.get("output_format") == OUTPUT_FORMAT, "Prepare a new run for the answer-only prompt"
    if args.command == "approve-smoke":
        smoke = read(out / "smoke.json")
        assert smoke["config_signature"] == signature and args.review_note
        for row in rows:
            if row["question_id"] in smoke_ids(rows):
                validate_saved(read(out / "responses" / (row["question_id"] + ".json")), row, signature)
        smoke.update(status="passed", review_note=args.review_note, reviewed_at=time.time())
        write(out / "smoke.json", smoke)
    elif args.command in {"smoke", "run"}:
        if args.command == "run":
            smoke = read(out / "smoke.json")
            assert smoke["status"] == "passed" and smoke["config_signature"] == signature
        run_requests(rows, out, signature, args.command, args.budget_usd, args.workers)
    print(json.dumps(score(rows, out, signature), indent=2), flush=True)


if __name__ == "__main__":
    main()
