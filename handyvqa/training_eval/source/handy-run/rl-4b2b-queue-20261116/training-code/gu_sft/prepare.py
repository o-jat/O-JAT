"""Verify a distilled release and its RGB clips, enrich metadata, and split it."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .data import audit, read_data, tagged_json, question_options, check_split_overlap
from .split import split_rows
from .task_prompt import rewrite_instruction, TASK_INSTRUCTION_SHA256


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def enrich(rows, media, questions, root):
    """Join by full resolved path; do not rely on basenames or row order."""
    by_path, by_id = {}, {}
    for item in media:
        path = str((root / item["video_path"]).resolve())
        if path in by_path:
            raise ValueError(f"Duplicate manifest path: {path}")
        by_path[path] = item
    for question in questions:
        qid = question["question_id"]
        if qid in by_id:
            raise ValueError(f"Duplicate QA ID: {qid}")
        by_id[qid] = question
    used = set()
    for row in rows:
        if row["input"] not in by_path:
            raise ValueError(f"SFT input absent from manifest: {row['input']}")
        item = by_path[row["input"]]
        qid = item["question_id"]
        question = by_id[qid]
        for left, right in (("ego4d_video_id", "video_id"), ("narration_uid", "narration_uid"),
                            ("category", "question_type"), ("custom_id", "custom_id")):
            if item[left] != question[right]:
                raise ValueError(f"Metadata mismatch for {qid}: {left}")
        if question_options(row) != question["options"]:
            raise ValueError(f"Question options mismatch: {qid}")
        # Check the question embedded in the instruction as well as the options.
        if json.dumps(question["question"], ensure_ascii=False) not in row["instruction"]:
            raise ValueError(f"Question text mismatch: {qid}")
        if row["_stage"] == "answer" and tagged_json(row["output"], "answer")["answer"] not in question["answer_idx"]:
            raise ValueError(f"Answer label mismatch: {qid}")
        row.update({key: question[key] for key in
                    ("question_id", "video_id", "narration_uid", "question_type", "custom_id")})
        row["video_sha256"] = item["video_sha256"]
        used.add(qid)
    if used != set(by_id) or used != {m["question_id"] for m in media}:
        raise ValueError("SFT, QA and media manifests do not cover the same questions")
    return rows


def summarize(rows):
    return {**audit(rows), "source_videos": len({r["video_id"] for r in rows}),
            "categories": dict(Counter(r["question_type"] for r in rows if r["_stage"] == "answer"))}


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps({k: v for k, v in row.items() if not k.startswith("_")},
                                    ensure_ascii=False) + "\n")


def smoke_rows(rows):
    """One complete, long-text trajectory per category, from this split only."""
    chosen = {}
    for row in rows:
        if row["_stage"] == "answer":
            category = row["question_type"]
            if category not in chosen or len(str(row)) > len(str(chosen[category])):
                chosen[category] = row
    ids = {r["question_id"] for r in chosen.values()}
    return [r for r in rows if r["question_id"] in ids]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--sft-file", default="sft_training_summary.jsonl")
    p.add_argument("--validation-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    root, output = Path(args.dataset_root).resolve(), Path(args.output_dir).resolve()
    if output.exists():
        raise ValueError("Output directory already exists; use a new preparation version")
    release = json.loads((root / "release_manifest.json").read_text())
    expected = {item["path"]: item["sha256"] for item in release["files"]}
    files = (args.sft_file, "selected_train.jsonl", "media_manifest.jsonl", "label_corrections.json")
    hashes = {name: sha256(root / name) for name in files}
    for name, digest in hashes.items():
        if digest != expected[name]:
            raise ValueError(f"Release checksum mismatch: {name}")
    rows = read_data(root / args.sft_file, video_root=root)
    media, qa = read_jsonl(root / "media_manifest.jsonl"), read_jsonl(root / "selected_train.jsonl")
    rows = enrich(rows, media, qa, root)
    for row in rows:
        row['instruction'] = rewrite_instruction(row['instruction'])
    media_bytes = 0
    for index, item in enumerate(media, 1):
        path = (root / item["video_path"]).resolve()
        if sha256(path) != item["video_sha256"]:
            raise ValueError(f"Video checksum mismatch: {path}")
        media_bytes += path.stat().st_size
        if index % 100 == 0:
            print(f"Verified {index}/{len(media)} video hashes", flush=True)
    train, validation = split_rows(rows, args.validation_fraction, args.seed)
    check_split_overlap(train, validation)
    for split in (train, validation):
        if {r["question_type"] for r in split} != {r["question_type"] for r in rows}:
            raise ValueError("A split is missing a category; choose another split seed")
    output.mkdir(parents=True)
    sets = {"train": train, "validation": validation,
            "smoke-train": smoke_rows(train), "smoke-validation": smoke_rows(validation)}
    for name, records in sets.items():
        write_rows(output / f"{name}.jsonl", records)
    report = {"dataset_root": str(root), "release_manifest_sha256": sha256(root / "release_manifest.json"),
              "source_sha256": hashes, "seed": args.seed, "validation_fraction": args.validation_fraction,
              "group_by": "video_id", "verified_videos": len(media), "verified_media_bytes": media_bytes,
              "splits": {name: summarize(records) for name, records in sets.items()},
              "output_sha256": {name: sha256(output / f"{name}.jsonl") for name in sets},
              "evaluation_context": "supplied_history", "official_evaluation_split": False,
              "task_instruction_sha256": TASK_INSTRUCTION_SHA256}
    (output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
