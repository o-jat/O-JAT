from __future__ import annotations
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

_ANCHORS = ("Phys-AD/", "PhysAD/")


def _parse_path(video_path: str):
    norm = str(video_path).replace("\\", "/")
    for anchor in _ANCHORS:
        idx = norm.find(anchor)
        if idx != -1:
            rel = norm[idx + len(anchor) :]
            break
    else:
        return None
    if "." in rel.rsplit("/", 1)[-1]:
        rel = rel.rsplit(".", 1)[0]
    parts = rel.split("/")
    if len(parts) < 2:
        return None
    return (parts[0], rel)


def _extract(video_path: Path, out_dir: Path, max_long_side: int, quality: int) -> int:
    if out_dir.is_dir() and any(out_dir.glob("*.jpg")):
        return len(list(out_dir.glob("*.jpg")))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if max_long_side > 0 and max(h, w) > max_long_side:
            s = max_long_side / max(h, w)
            frame = cv2.resize(
                frame,
                (int(round(w * s)), int(round(h * s))),
                interpolation=cv2.INTER_AREA,
            )
        cv2.imwrite(
            str(out_dir / f"{n:07d}.jpg"),
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        n += 1
    cap.release()
    return n


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--vqa", default="./data/PhysAD_VQA.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument(
        "--out_root",
        default="./outputs/physad_frames",
        help="Frames go to <out_root>/Phys-AD/<cat>/<split>/<id>/.",
    )
    ap.add_argument("--out_jsonl", default="./data/PhysAD_VQA_frames_test.jsonl")
    ap.add_argument(
        "--frac",
        type=float,
        default=0.0,
        help="Proportional subset: take this fraction (0<f<=1) of EVERY (category, anomaly_type) cell, rounded, minimum 1.",
    )
    ap.add_argument(
        "--per_class",
        type=int,
        default=8,
        help="Videos per (category, normal/abnormal) cell.",
    )
    ap.add_argument(
        "--max_long_side",
        type=int,
        default=960,
        help="Maximum decoded frame dimension; 0 preserves the original resolution.",
    )
    ap.add_argument("--jpeg_quality", type=int, default=90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="Report the selection and exit without decoding anything.",
    )
    args = ap.parse_args()
    entries = []
    with open(args.vqa) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if e.get("split") != args.split:
                continue
            parsed = _parse_path(e.get("video_path", ""))
            if not parsed:
                continue
            e["_cat"], e["_rel"] = parsed
            e["_abnormal"] = e.get("answer", "").strip().lower() == "abnormal"
            _p = e["_rel"].split("/")
            e["_atype"] = _p[2] if len(_p) >= 4 else "normal"
            entries.append(e)
    if not entries:
        raise SystemExit(
            f"No split='{args.split}' entries with a parseable path in {args.vqa}"
        )
    if args.frac and args.frac > 0:
        cells = defaultdict(list)
        for e in entries:
            cells[e["_cat"], e["_atype"]].append(e)
    else:
        cells = defaultdict(list)
        for e in entries:
            cells[e["_cat"], e["_abnormal"]].append(e)
    rng = np.random.default_rng(args.seed)
    selected = []
    for key in sorted(cells, key=lambda k: (str(k[0]), str(k[1]))):
        bucket = cells[key]
        order = rng.permutation(len(bucket))
        bucket = [bucket[i] for i in order]
        if args.frac and args.frac > 0:
            take = max(1, int(round(args.frac * len(bucket))))
            selected.extend(bucket[:take])
        else:
            selected.extend(bucket if args.per_class <= 0 else bucket[: args.per_class])
    selected.sort(key=lambda e: e["_rel"])
    n_abn = sum((1 for e in selected if e["_abnormal"]))
    cats = Counter((e["_cat"] for e in selected))
    print(f"Split '{args.split}': {len(entries)} videos available")
    mode = (
        f"frac={args.frac}"
        if args.frac and args.frac > 0
        else f"per_class={args.per_class or 'all'}"
    )
    print(
        f"Selected {len(selected)} videos -- {n_abn} abnormal / {len(selected) - n_abn} normal across {len(cats)} categories ({mode})"
    )
    print("  per category:", dict(sorted(cats.items())))
    if args.frac and args.frac > 0:
        types = Counter((e["_atype"] for e in selected))
        print(
            f"  anomaly types kept: {len(types)} / {len({e['_atype'] for e in entries})} present in the split"
        )
        print("  per type:", dict(sorted(types.items())))
    if args.dry_run:
        return
    out_root = Path(args.out_root)
    rows, total_frames, failed = ([], 0, [])
    for i, e in enumerate(selected, 1):
        src = Path(e["video_path"])
        dst = out_root / "Phys-AD" / e["_rel"]
        n = _extract(src, dst, args.max_long_side, args.jpeg_quality)
        if n == 0:
            failed.append(str(src))
            continue
        total_frames += n
        row = {k: v for (k, v) in e.items() if not k.startswith("_")}
        row["orig_video_path"] = str(src)
        row["video_path"] = str(dst)
        row["num_frames"] = n
        rows.append(row)
        if i % 25 == 0 or i == len(selected):
            print(f"  [{i}/{len(selected)}] {total_frames} frames extracted")
    Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_jsonl, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nWrote {len(rows)} entries -> {args.out_jsonl}")
    print(f"Frames under {out_root / 'Phys-AD'} ({total_frames} total)")
    if failed:
        raise RuntimeError(f"{len(failed)} videos could not be decoded: {failed[:3]}")


if __name__ == "__main__":
    main()
