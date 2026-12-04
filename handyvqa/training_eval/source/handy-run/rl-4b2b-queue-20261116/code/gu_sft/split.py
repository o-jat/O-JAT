"""Split complete trajectories by source video, falling back to clip paths."""
import argparse
import json
import random
from pathlib import Path
from .data import read_data, audit, check_split_overlap


def split_rows(rows, fraction=0.1, seed=42):
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1")
    audit(rows)
    key = "video_id" if any(row.get("video_id") for row in rows) else "input"
    if any(not isinstance(row.get(key), str) or not row[key] for row in rows):
        raise ValueError(f"Every row must have a nonempty {key}; partial source metadata is unsafe")
    videos = sorted({row[key] for row in rows})
    if len(videos) < 2:
        raise ValueError("Need at least two videos for disjoint splits")
    random.Random(seed).shuffle(videos)
    count = max(1, min(len(videos) - 1, round(len(videos) * fraction)))
    held_out = set(videos[:count])
    train = [r for r in rows if r[key] not in held_out]
    validation = [r for r in rows if r[key] in held_out]
    check_split_overlap(train, validation)
    return train, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True, help="New directory; refuses overwrite")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video-root")
    parser.add_argument("--input-prefix")
    args = parser.parse_args()
    if args.input_prefix and not args.video_root:
        parser.error("--input-prefix requires --video-root")
    rows = read_data(args.data, args.video_root, args.input_prefix, check_media=False)
    train, validation = split_rows(rows, args.validation_fraction, args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    for name, records in (("train", train), ("validation", validation)):
        with (output / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps({k: v for k, v in row.items() if not k.startswith("_")},
                                        ensure_ascii=False) + "\n")
        print(name, json.dumps(audit(records)))


if __name__ == "__main__":
    main()
