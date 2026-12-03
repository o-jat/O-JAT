from __future__ import annotations
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("rlenv_hintfree")


def _video_key(path: str) -> str:
    from data_utils import video_key as k

    return k(path)


def _load_subset(subset_jsonl: str, split_tag: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(subset_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("split") != split_tag:
                continue
            vp = str(r.get("video_path", ""))
            if vp:
                out[_video_key(vp)] = vp
    return out


def _init_registry(args) -> None:
    import inference

    inference._REGISTRY = inference.ModelRegistry()

    inference._REGISTRY.load_segment_tool(verbose=args.verbose)
    inference._REGISTRY.load_track_specialist(
        args.adapter,
        hf_token=args.hf_token,
        max_frames=args.max_frames,
        max_image_size=args.max_image_size,
    )
    logger.info(
        "track tool = track path, adapter=%r (adapter-free means the bare resident 32B).",
        args.adapter,
    )


def _gen_one(backend, seq_dir: str) -> Dict[str, Any]:
    t0 = time.time()
    backend.prepare_sample(seq_dir)
    raw_objs = backend.tool_segment()
    try:
        objects = json.loads(raw_objs)
    except Exception:
        objects = None
    if not isinstance(objects, list) or not objects:
        return {
            "error": f"segment returned no objects: {str(raw_objs)[:300]}",
            "seconds": round(time.time() - t0, 1),
        }
    objects = [str(o) for o in objects]
    narrate = backend.tool_narrate(objects)
    if not isinstance(narrate, str) or narrate.lower().startswith("error"):
        return {
            "error": f"narrate failed: {str(narrate)[:300]}",
            "objects": objects,
            "seconds": round(time.time() - t0, 1),
        }
    track = backend.tool_track()
    if not isinstance(track, str) or track.lower().startswith("error"):
        return {
            "error": f"track failed: {str(track)[:300]}",
            "objects": objects,
            "narrate": narrate,
            "seconds": round(time.time() - t0, 1),
        }
    return {
        "objects": objects,
        "narrate": narrate,
        "track": track,
        "seq_dir": seq_dir,
        "seconds": round(time.time() - t0, 1),
        "hint_free": True,
    }


def mode_gen(args) -> int:
    jobs: List[Tuple[str, str]] = []
    with open(args.frames_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            seq = str(r.get("video_path", ""))
            if seq:
                jobs.append((_video_key(seq), seq))
    jobs.sort(key=lambda j: j[0])
    if not jobs:
        logger.error("no videos in %s", args.frames_jsonl)
        return 1
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        jobs = jobs[i::n]
        logger.info("Shard %d/%d -> %d video(s).", i, n, len(jobs))
    out_dir = Path(args.cache_root) / "hintfree"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        (k, s)
        for (k, s) in jobs
        if args.overwrite
        or not (out_dir / f"{k}.json").is_file()
        or "error" in json.loads((out_dir / f"{k}.json").read_text())
    ]
    logger.info(
        "%d video(s) to generate (%d already cached).", len(todo), len(jobs) - len(todo)
    )
    if not todo:
        return 0
    _init_registry(args)
    import inference

    backend = inference.ToolSpace(
        base_dir=str(Path(__file__).resolve().parent),
        verbose=args.verbose,
        vlm_model="qwen",
        tool_cache_mode=args.tool_cache,
        tool_model_id=os.environ.get("TOOL_VLM_MODEL_ID", ""),
    )
    t_start = time.time()
    for i, (key, seq) in enumerate(todo, 1):
        try:
            rec = _gen_one(backend, seq)
        except Exception as e:
            logger.exception("%s failed", key)
            rec = {"error": f"{type(e).__name__}: {e}"}
        finally:
            backend.cleanup_sample()
        rec["adapter"] = args.adapter
        rec["video_key"] = key
        (out_dir / f"{key}.json").write_text(json.dumps(rec, ensure_ascii=False))
        done, dt = (i, time.time() - t_start)
        eta = dt / done * (len(todo) - done) / 3600.0
        logger.info(
            "[%d/%d] %s  objects=%s  %.1fs  (eta %.1f h)%s",
            i,
            len(todo),
            key,
            len(rec.get("objects", []) or []),
            rec.get("seconds", 0.0),
            eta,
            "  ERROR" if "error" in rec else "",
        )
    return 0


def mode_merge(args) -> int:
    cache_root = Path(args.cache_root) / "hintfree"
    cache: Dict[str, Dict[str, Any]] = {}
    for p in sorted(cache_root.glob("*.json")):
        try:
            cache[p.stem] = json.loads(p.read_text())
        except Exception as e:
            logger.warning("unreadable %s (%s); ignoring.", p, e)
    logger.info("%d cached generation(s) under %s.", len(cache), cache_root)
    subset = _load_subset(args.subset, args.split_tag)
    if not subset:
        logger.error("no rows tagged split=%r in %s", args.split_tag, args.subset)
        return 1
    ok = {k for k in subset if k in cache and "error" not in cache[k]}
    bad = {k for k in subset if k in cache and "error" in cache[k]}
    cover = len(ok) / max(1, len(subset))
    logger.info(
        "subset videos: %d | regenerated %d | failed %d | never run %d (coverage %.1f %%)",
        len(subset),
        len(ok),
        len(bad),
        len(subset) - len(ok) - len(bad),
        100 * cover,
    )
    if cover < args.min_coverage:
        missing = sorted(set(subset) - ok)[:10]
        logger.error(
            "coverage %.1f %% < %.1f %%. A corpus that mixes hint-free and hint-conditioned rows cannot be read as a measurement of either. Re-run the failed shards. Missing: %s%s",
            100 * cover,
            100 * args.min_coverage,
            missing,
            " ..." if len(set(subset) - ok) > 10 else "",
        )
        return 1
    n_in = n_out = n_repl = 0
    with open(args.input, "r", encoding="utf-8") as fin, open(
        args.output, "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n_in += 1
            key = _video_key(str(row.get("input", "")))
            if key not in ok:
                continue
            rec = cache[key]
            hist = row.get("history") or []
            info = [
                json.dumps(rec["objects"], ensure_ascii=False),
                rec["narrate"],
                rec["track"],
            ]
            for i in range(min(len(hist), 3)):
                item = hist[i]
                if isinstance(item, (list, tuple)) and len(item) > 1:
                    hist[i] = [item[0], f"<information>{info[i]}</information>"]
                    n_repl += 1
            row["history"] = hist
            row["rl_env"] = "hintfree/" + rec.get("adapter", "base")
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_out += 1
    logger.info(
        "read %d row(s); wrote %d row(s) for %d video(s); replaced %d <information> block(s).",
        n_in,
        n_out,
        len(ok),
        n_repl,
    )
    logger.info("-> %s", args.output)
    return 0


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--mode", required=True, choices=["gen", "merge"])
    p.add_argument("--cache_root", default="./outputs/rl_env_hintfree")
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--frames_jsonl",
        help="prep_physad_frames.py output; video_path is the FRAMES dir",
    )
    p.add_argument(
        "--adapter",
        default="base",
        help="'base' (default) runs the bare 32B -- the hint-free environment.",
    )
    p.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", ""))
    p.add_argument("--max_frames", type=int, default=8)
    p.add_argument("--max_image_size", type=int, default=512)
    p.add_argument("--tool_cache", default="rw", choices=["rw", "read", "off"])
    p.add_argument("--shard", default="", help="i/n")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--input", help="Plan A agentic SFT jsonl (the RL corpus source)")
    p.add_argument("--output", help="hint-free corpus to write")
    p.add_argument("--subset", help="the balanced-subset VQA jsonl")
    p.add_argument("--split_tag", default="s2bal")
    p.add_argument("--min_coverage", type=float, default=0.98)
    return p


def main() -> int:
    args = get_parser().parse_args()
    if args.mode == "gen":
        if not args.frames_jsonl:
            logger.error("--frames_jsonl is required for --mode gen")
            return 2
        return mode_gen(args)
    for req in ("input", "output", "subset"):
        if not getattr(args, req):
            logger.error("--%s is required for --mode merge", req)
            return 2
    return mode_merge(args)


if __name__ == "__main__":
    sys.exit(main())
