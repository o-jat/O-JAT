"""Apply the recorded PhysAD split and rebase the supplied training data."""

import argparse
import json
import os
from pathlib import Path
import tempfile

from data_utils import read_jsonl, write_jsonl

BASE = Path(__file__).resolve().parent


def relative_path(path):
    parts = Path(path).parts
    for anchor in ("Phys-AD", "PhysAD"):
        if anchor in parts:
            return Path(*parts[parts.index(anchor) + 1 :])
    raise ValueError(f"Expected a Phys-AD path: {path}")


def rebase_sft(path, root, allowed):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False
        ) as target:
            temporary = Path(target.name)
            with path.open() as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    relative = relative_path(row["input"])
                    if relative.as_posix() not in allowed:
                        raise ValueError(
                            f"SFT video is outside the training split: {relative}"
                        )
                    row["input"] = str(root / relative)
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare(root, output, sft_path=None):
    root = Path(root).resolve()
    supplied = {
        relative_path(r["video_path"]).as_posix(): r
        for r in read_jsonl(BASE / "data" / "PhysAD_VQA.jsonl")
    }
    rows, seen, train = [], set(), set()
    for split in ("mask", "train", "test"):
        manifest = BASE / "splits" / f"physad_{split}.txt"
        for relative in manifest.read_text().splitlines():
            if relative in seen:
                raise ValueError(f"Duplicate split identity: {relative}")
            seen.add(relative)
            path = root / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            row = dict(supplied[relative])
            if row["split"] != split:
                raise ValueError(f"Supplied annotation and split disagree: {relative}")
            row["video_path"] = str(path)
            rows.append(row)
            if split == "train":
                train.add(relative)
    if sft_path is not None:
        rebase_sft(sft_path, root, train)
    write_jsonl(output, rows)
    print(f"Wrote {len(rows)} videos to {output}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        required=True,
        help="Phys-AD directory containing category directories",
    )
    parser.add_argument("--output", default="data/PhysAD_VQA.jsonl")
    parser.add_argument("--sft", default="data/PhysAD_VQA_sft.jsonl")
    args = parser.parse_args()
    prepare(args.root, args.output, args.sft)
