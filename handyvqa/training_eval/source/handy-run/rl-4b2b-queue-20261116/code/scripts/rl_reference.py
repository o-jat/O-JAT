#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from datasets import Dataset, Image as HFImage, Sequence as HFSequence
from PIL import Image as PILImage
from transformers import AutoProcessor
from trl import GRPOConfig, GRPOTrainer

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# GRPO consumes images lazily via datasets.Image, which can only decode image
# files — not videos. PhysAD inputs are .mp4 files, so we extract frames to a
# persistent JPEG cache once and hand the cached paths to the dataset. IPAD
# (frame directories) is unaffected. Override with --frame_cache_dir.
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_FRAME_CACHE_DIR = os.environ.get("RL_FRAME_CACHE", "/work/nvme/bgiv/qilong/rl_frame_cache")


# Frames are written to the cache at the SIZE THE MODEL WILL SEE. sft.py /
# planB_sft.py thumbnail every frame to --max_image_size (512) "so the
# per-frame vision-token budget matches inference", and inference.py uses the
# same cap. This extractor did neither: it cv2.imwrite'd the raw decode, so a
# 1920x1080 PhysAD frame reached the processor whole -- 2 040 vision tokens
# instead of 144, a 14x blow-up, x8 frames = 16 320 vision tokens per sequence.
#
# That is what OOM'd jobs 21602579 / 21621082 / 21621083 at step 0: GRPO holds
# num_generations sequences at once, so the prefill batch reached ~143k tokens
# and the MLP asked for a 3.28 GiB block on a full 140 GB H200. It was also a
# silent train/inference mismatch -- the policy was SFT'd on 512 px thumbnails
# and would have been RL-tuned on 1080 p.
#
# The cache key includes the size so old full-resolution extractions are never
# silently reused (this function is idempotent on the directory name).
def _resize_frame(fr, max_image_size: int):
    if not max_image_size or max_image_size <= 0:
        return fr
    h, w = fr.shape[:2]
    scale = max_image_size / float(max(h, w))
    if scale >= 1.0:
        return fr
    return cv2.resize(fr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                      interpolation=cv2.INTER_AREA)


def _video_to_frame_paths(video_path: Path, max_frames: int,
                          max_image_size: int = 512) -> List[str]:
    """Extract up to max_frames evenly-spaced frames from a video into the JPEG
    cache and return their paths. Idempotent: reuses an existing extraction."""
    if not HAS_CV2:
        logger.warning("cv2 unavailable; cannot decode video %s", video_path)
        return []
    key = hashlib.md5(str(video_path).encode()).hexdigest()[:16]
    out_dir = Path(_FRAME_CACHE_DIR) / f"{video_path.stem}_{key}_s{max_image_size}"
    if out_dir.exists():
        cached = sorted(out_dir.glob("frame_*.jpg"))
        if cached:
            return [str(p) for p in cached]
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        logger.warning("No frames decoded from %s", video_path)
        return []
    picked = _evenly_sample(list(range(len(frames))), max_frames)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, fi in enumerate(picked):
        p = out_dir / f"frame_{i:03d}.jpg"
        cv2.imwrite(str(p), _resize_frame(frames[fi], max_image_size))
        paths.append(str(p))
    return paths

TOOL_ORDER = ["segment", "narrate", "track"]
REASONING_STEPS = [
    "###observation",
    "###expectation",
    "###comparison",
    "###causation",
    "###classification",
    "###severity",
]


def _evenly_sample(items: Sequence[Any], n: int) -> List[Any]:
    items = list(items)
    if n <= 0:
        return []
    if len(items) <= n:
        return items
    if n == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def _warn_if_large_image(path: Path, max_image_size: int) -> None:
    if max_image_size <= 0:
        return
    try:
        with PILImage.open(path) as img:
            w, h = img.size
        if max(w, h) > max_image_size:
            logger.warning(
                "Image %s is %dx%d, larger than max_image_size=%d; it will still be loaded lazily and resized by the processor.",
                path, w, h, max_image_size
            )
    except Exception as e:
        logger.warning("Could not inspect image size for %s: %s", path, e)


def _collect_local_image_paths(input_spec: Any, max_frames: int, max_image_size: int) -> List[str]:
    """
    Supports:
      - a single local image path
      - a local directory of images
      - a list/tuple of local image paths
      - a JSON list string of paths

    No image bytes are cached here. Only paths are stored in the dataset.
    Images are decoded later, on demand, by datasets.Image + TRL.
    """
    if input_spec is None:
        return []

    if isinstance(input_spec, (list, tuple)):
        out: List[str] = []
        for item in input_spec:
            out.extend(_collect_local_image_paths(item, max_frames=1, max_image_size=max_image_size))
        return _evenly_sample(out, max_frames)

    if not isinstance(input_spec, str):
        return []

    s = input_spec.strip()
    if not s:
        return []

    if s.startswith("[") and s.endswith("]"):
        try:
            maybe_list = json.loads(s)
            if isinstance(maybe_list, list):
                return _collect_local_image_paths(maybe_list, max_frames=max_frames, max_image_size=max_image_size)
        except Exception:
            pass

    p = Path(s).expanduser()

    if p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in exts)
        files = _evenly_sample(files, max_frames)
        for f in files:
            _warn_if_large_image(f, max_image_size)
        return [str(f) for f in files]

    if p.is_file():
        suffix = p.suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            _warn_if_large_image(p, max_image_size)
            return [str(p)]
        if suffix in VIDEO_EXTS:
            return _video_to_frame_paths(p, max_frames, max_image_size)
        logger.warning("Unsupported file type for input path: %s", p)
        return []

    logger.warning("Input path not found: %s", p)
    return []


# --- SUBSAMPLING ------------------------------------------------------------
# A full GRPO pass over PhysAD_VQA_sft.jsonl (19 996 rows) is ~545 h, so any
# real RL run is a subsample. HOW that subsample is drawn is not a detail:
#
#   PhysAD_VQA_sft.jsonl is SORTED. Rows 0-11631 are the 2 908 NORMAL videos
#   (zero anomalies in the GT answer) and rows 11632+ are the 2 091 ABNORMAL
#   ones, and within each block the videos are grouped by category
#   (rubber_band, toothpaste, fan, ... car). Head truncation therefore yields a
#   training set with ZERO positive examples drawn from 2-3 of the 20 object
#   categories -- `_r_anomaly_accuracy` is then maximised by always emitting
#   "anomalies": [], which is exactly the degenerate policy GRPO would learn.
#
# `stratified` (the default for real runs) fixes both axes at once.
_CATEGORY_RE = re.compile(r"Phys-?AD/([^/]+)/")


def _row_category(row: Dict[str, Any]) -> str:
    """Object category of a sample ('car', 'gear', ...). '?' if unrecognised."""
    src = str(row.get("input", "") or row.get("image", "") or "")
    m = _CATEGORY_RE.search(src)
    return m.group(1) if m else "?"


def _row_video(row: Dict[str, Any]) -> str:
    """The video a row belongs to; the 4 rounds of one video share this key."""
    return str(row.get("input", "") or row.get("image", "") or "")


def _answer_is_abnormal(gt_output: str) -> bool:
    """True if the answer-round GT lists at least one anomaly."""
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", gt_output, re.DOTALL)
    if not m:
        return False
    body = re.sub(r"^```(?:json)?\s*", "", m.group(1).strip())
    body = re.sub(r"\s*```$", "", body)
    try:
        return bool(json.loads(body).get("anomalies"))
    except Exception:
        return False


def _stratified_sample(parsed: List[Dict[str, Any]], max_samples: int,
                       answer_frac: float, seed: int,
                       answer_abnormal_frac: float = 0.5) -> List[Dict[str, Any]]:
    """Draw ``max_samples`` rows balanced over (category x normal/abnormal),
    with ``answer_frac`` of the budget spent on answer rounds.

    Videos -- not rows -- are the sampling unit, so a selected video keeps its
    rounds consistent. Strata are visited round-robin, so every category and
    both labels are represented from the very first row of the budget; the
    small categories (liquid: 15 videos) simply run dry earlier than car (835).

    Two budgets are set here, and both exist because a GRPO group whose rollouts
    all score alike contributes no gradient (VAD_RL.md S6.3):

    * ``answer_frac`` -- tool rounds are format-saturated after SFT, so they are
      mostly dead budget; the answer rounds carry the semantic reward. It
      defaults to 0.7. The tool remainder is still enough to cover all three
      transitions (the tool draw cycles ``round_idx``), just not in thirds of
      the whole run.
    * ``answer_abnormal_frac`` -- the label quota on the answer rounds,
      defaulting to 0.5. A normal video cannot produce a gradient once the
      policy is right about it: every rollout answers "no anomalies" and scores
      a flat 1.0. The source pool is 2 908 normal / 2 091 abnormal, so without
      an explicit quota the draw inherits that surplus.
    """
    by_video: Dict[str, Dict[str, Any]] = {}
    for e in parsed:
        vid = _row_video(e["row"])
        rec = by_video.setdefault(vid, {"category": _row_category(e["row"]),
                                        "abnormal": False, "answer": [], "tool": []})
        if e["turn_type"] == "answer":
            rec["answer"].append(e)
            if _answer_is_abnormal(e["gt_output"]):
                rec["abnormal"] = True
        else:
            rec["tool"].append(e)

    # Deterministic shuffle inside each (category, label) stratum.
    rng = np.random.default_rng(seed)
    strata: Dict[tuple, List[Dict[str, Any]]] = {}
    for vid, rec in by_video.items():
        strata.setdefault((rec["category"], rec["abnormal"]), []).append(rec)
    for key in strata:
        order = rng.permutation(len(strata[key]))
        strata[key] = [strata[key][i] for i in order]

    def _round_robin(keys: List[tuple]) -> List[Dict[str, Any]]:
        """Interleave the given strata -> an ordering balanced over categories
        at every prefix length; small categories simply run dry earlier."""
        order: List[Dict[str, Any]] = []
        idx = 0
        while True:
            progressed = False
            for key in keys:
                if idx < len(strata[key]):
                    order.append(strata[key][idx])
                    progressed = True
            if not progressed:
                return order
            idx += 1

    all_keys = sorted(strata, key=lambda k: (str(k[0]), k[1]))
    abn_keys = [k for k in all_keys if k[1]]
    nor_keys = [k for k in all_keys if not k[1]]
    video_order = _round_robin(all_keys)
    order_by_label = {True: _round_robin(abn_keys), False: _round_robin(nor_keys)}

    n_answer = min(int(round(max_samples * answer_frac)), max_samples)
    n_tool = max_samples - n_answer

    # Explicit label quota on the answer rounds. Round-robin over
    # (category x label) alone does NOT come out balanced: strata run dry at
    # different rates, and the source pool is 2 908 normal / 2 091 abnormal, so
    # at 450 answer rows it drifted to 195 abnormal / 255 normal. A normal video
    # is structurally incapable of producing a GRPO gradient once the policy is
    # right about it -- every rollout says "no anomalies" and scores a flat 1.0
    # -- so the normal surplus is dead budget. Quota the two halves separately.
    n_answer_abn = min(int(round(n_answer * answer_abnormal_frac)), n_answer)
    n_answer_nor = n_answer - n_answer_abn

    picked: List[Dict[str, Any]] = []
    seen: set = set()
    draws = (("answer", n_answer_abn, order_by_label[True]),
             ("answer", n_answer_nor, order_by_label[False]),
             ("tool", n_tool, video_order))
    for pool, budget, order in draws:
        taken = 0
        base = 0
        slot = 0
        while taken < budget:
            progressed = False
            for rec in order:
                # For tool rows, cycle the round index across successive picks so
                # the budget covers all three transitions (None->segment,
                # segment->narrate, narrate->track) in equal thirds. Taking
                # round_idx 0 from every video first -- as this loop used to --
                # spends the whole budget on round A, so `_r_tool_sequence` only
                # ever trains "start with segment" and the successor rule is never
                # exercised. Answer rows have one round per video, so they are
                # unaffected.
                r_idx = (base + slot % 3) if pool == "tool" else base
                if r_idx >= len(rec[pool]):
                    continue
                e = rec[pool][r_idx]
                if e["lineno"] in seen:
                    continue
                seen.add(e["lineno"])
                picked.append(e)
                taken += 1
                slot += 1
                progressed = True
                if taken >= budget:
                    break
            if not progressed:
                break
            base += 1
        if taken < budget:
            logger.warning("Only %d of %d requested %s rows available; the "
                           "label quota could not be met exactly.",
                           taken, budget, pool)

    picked.sort(key=lambda e: e["lineno"])
    return picked


def _log_composition(parsed: List[Dict[str, Any]], label: str) -> None:
    from collections import Counter
    cats = Counter(_row_category(e["row"]) for e in parsed)
    turns = Counter(e["turn_type"] for e in parsed)
    ans = [e for e in parsed if e["turn_type"] == "answer"]
    n_abn = sum(1 for e in ans if _answer_is_abnormal(e["gt_output"]))
    logger.info("%s: %d rows | turns=%s | answer rounds: %d abnormal / %d normal "
                "| %d categories (min=%d, max=%d)",
                label, len(parsed), dict(turns), n_abn, len(ans) - n_abn,
                len(cats), min(cats.values()) if cats else 0,
                max(cats.values()) if cats else 0)
    if ans and (n_abn == 0 or n_abn == len(ans)):
        logger.error("*** DEGENERATE RL SET: every answer round has the same label. "
                     "anomaly_accuracy is maximised by a constant policy. "
                     "Use --sample_strategy stratified. ***")


def _limit_samples(rows, max_samples, key=None):
    """Keep only the first ``max_samples`` rows (head truncation).

    ``max_samples <= 0`` disables the cap, i.e. normal full training.
    Kept for smoke tests / backwards compatibility; see `_stratified_sample`
    for why this must NOT be used to draw a real RL subset from PhysAD.
    """
    if not max_samples or max_samples <= 0:
        return rows
    return rows[:max_samples]


def _normalize_history(history: Any) -> List[Any]:
    if history is None:
        return []
    if isinstance(history, list):
        return history
    if isinstance(history, str):
        try:
            parsed = json.loads(history)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return []


def _build_prompt_messages(row: Dict[str, Any], num_images: int) -> List[Dict[str, Any]]:
    """
    Conversational prompt for GRPO VLM.
    Must use standard multimodal list-of-dicts format.
    """
    messages: List[Dict[str, Any]] = []

    # 1. System Prompt
    system_text = str(row.get("system", "") or "").strip()
    if system_text:
        messages.append({
            "role": "system", 
            "content": [{"type": "text", "text": system_text}]
        })

    # 2. User Prompt (Images + Instruction)
    user_content: List[Dict[str, Any]] = [{"type": "image"}] * num_images
    instruction = str(row.get("instruction", "") or "").strip()
    user_content.append({"type": "text", "text": instruction if instruction else " "})
    
    messages.append({"role": "user", "content": user_content})

    # 3. History
    history = _normalize_history(row.get("history", []))
    for item in history:
        assistant_text = ""
        info_text = ""

        if isinstance(item, dict):
            assistant_text = str(item.get("assistant", item.get("assistant_text", "")) or "")
            info_text = str(item.get("information", item.get("info", item.get("info_text", ""))) or "")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            assistant_text = str(item[0] or "")
            info_text = str(item[1] or "")
        else:
            continue

        messages.append({
            "role": "assistant", 
            "content": [{"type": "text", "text": assistant_text}]
        })
        messages.append({
            "role": "user", 
            "content": [{"type": "text", "text": f"<information>{info_text}</information>"}]
        })

    return messages


def _last_tool_in_history(history: Any) -> Optional[str]:
    for item in reversed(_normalize_history(history)):
        assistant_text = ""
        if isinstance(item, dict):
            assistant_text = str(item.get("assistant", item.get("assistant_text", "")) or "")
        elif isinstance(item, (list, tuple)) and len(item) >= 1:
            assistant_text = str(item[0] or "")
        else:
            continue

        m = re.search(r"<tool>\s*(.*?)\s*</tool>", assistant_text, re.DOTALL)
        if not m:
            continue
        try:
            tool_json = json.loads(m.group(1).strip())
            name = tool_json.get("name", "")
            if name in TOOL_ORDER:
                return name
        except Exception:
            continue
    return None


def _normalize_text_block(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        if x.get("type") == "text" and isinstance(x.get("text"), str):
            return x["text"]
        if "content" in x:
            return _normalize_text_block(x["content"])
        if "text" in x and isinstance(x["text"], str):
            return x["text"]
        return json.dumps(x, ensure_ascii=False)
    if isinstance(x, list):
        parts = [_normalize_text_block(y) for y in x]
        return "\n".join(p for p in parts if p)
    return str(x)


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return _normalize_text_block(completion.get("content", completion))
    if isinstance(completion, list):
        texts = []
        for item in completion:
            if isinstance(item, dict) and "content" in item:
                texts.append(_normalize_text_block(item["content"]))
            else:
                texts.append(_normalize_text_block(item))
        return "\n".join(t for t in texts if t).strip()
    return str(completion)


def _extract_answer_json(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    if not m:
        return None
    raw = m.group(1).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None


def _extract_anomalies(text: str) -> List[Dict[str, Any]]:
    parsed = _extract_answer_json(text)
    if not parsed:
        return []
    anomalies = parsed.get("anomalies", [])
    return anomalies if isinstance(anomalies, list) else []


def _r_tool_format(c: str) -> float:
    has_think = bool(re.search(r"<think>.*?</think>", c, re.DOTALL))
    has_tool = bool(re.search(r"<tool>.*?</tool>", c, re.DOTALL))
    return 1.0 if (has_think and has_tool) else 0.0


def _r_tool_json_valid(c: str) -> float:
    m = re.search(r"<tool>\s*(.*?)\s*</tool>", c, re.DOTALL)
    if not m:
        return 0.0
    try:
        td = json.loads(m.group(1).strip())
    except Exception:
        return 0.0
    if td.get("name", "") in TOOL_ORDER and isinstance(td.get("arguments"), dict):
        return 1.0
    return 0.5


def _r_tool_sequence(c: str, last_tool: Optional[str]) -> float:
    m = re.search(r"<tool>\s*(.*?)\s*</tool>", c, re.DOTALL)
    if not m:
        return 0.0
    try:
        tool_name = json.loads(m.group(1).strip()).get("name", "")
    except Exception:
        return 0.0

    expected = {None: "segment", "segment": "narrate", "narrate": "track", "track": None}
    exp = expected.get(last_tool)
    if exp is None:
        return 0.0
    return 1.0 if tool_name == exp else 0.0


def _r_answer_format(c: str) -> float:
    score = 0.0
    score += 0.3 if re.search(r"<think>.*?</think>", c, re.DOTALL) else 0.0
    score += 0.3 if re.search(r"<answer>.*?</answer>", c, re.DOTALL) else 0.0

    parsed = _extract_answer_json(c)
    if parsed:
        required = {"reasoning_trace", "anomalies", "overall_confidence", "summary"}
        score += 0.4 * len(required & set(parsed.keys())) / len(required)

    return min(score, 1.0)


def _r_reasoning_steps(c: str) -> float:
    parsed = _extract_answer_json(c)
    trace = ""
    if parsed:
        # `.get(k, "")` is a str even when the key is absent, so testing the
        # default and then indexing raised KeyError on any <answer> JSON that
        # omitted `reasoning_trace` -- a reward-function crash takes the whole
        # run down. Read the value once.
        candidate = parsed.get("reasoning_trace", "")
        if isinstance(candidate, str):
            trace = candidate

    if not trace:
        tm = re.search(r"<think>(.*?)</think>", c, re.DOTALL)
        trace = tm.group(1) if tm else c

    last_pos = -1
    count = 0
    lowered = trace.lower()
    for step in REASONING_STEPS:
        pos = lowered.find(step.lower())
        if pos != -1 and pos > last_pos:
            count += 1
            last_pos = pos
    return count / len(REASONING_STEPS)


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _token_dice(a: Any, b: Any) -> float:
    """Symmetric token-set overlap in [0,1]; 1.0 on an exact match.

    Anomaly labels are free-form (31 `anomaly_type` values, 788 distinct
    `anomaly_subtype` strings), so exact string equality is far too brittle:
    "unable_to_press" vs "unable to press" must not score 0. Dice over word
    tokens gives full credit for a match, partial credit for a near miss and
    0 for an unrelated label, with no model in the reward loop.
    """
    ta = set(_TOKEN_RE.findall(str(a).lower()))
    tb = set(_TOKEN_RE.findall(str(b).lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return 2.0 * len(ta & tb) / (len(ta) + len(tb))


def _r_video_level(c: str, gt_output: str, gt_context: str = "") -> float:
    """Did the model get the binary call right? 1.0 iff both agree on
    'is there any anomaly at all'.

    Prefers the dataset `context` label so the whole reward has ONE ground
    truth. Verified equivalent: over all 4 999 answer rows, "SFT target has a
    non-empty `anomalies` list" agrees with "`context` != normal" on 4 999/4 999
    (2 091 abnormal / 2 908 normal, zero disagreements), so this is a no-op on
    today's data and a guard if either side is ever regenerated."""
    pred_abnormal = any(isinstance(p, dict) for p in _extract_anomalies(c))
    if str(gt_context or "").strip():
        gt_abnormal = not _is_normal_context(gt_context)
    else:
        gt_abnormal = len(_extract_anomalies(gt_output)) > 0
    return 1.0 if pred_abnormal == gt_abnormal else 0.0


# ---------------------------------------------------------------------------
# Anomaly-type similarity  (VAD_RL.md S6.7)
# ---------------------------------------------------------------------------
#
# Run #2's `_r_anomaly_type` scored the completion against `gt_output` -- the
# SFT jsonl's answer JSON, whose labels are the OVAD orchestrator reasoner's OWN
# taxonomy (31 values: manipulation_failure 953, process_anomaly 626,
# material_anomaly 68, ...). `eval_general.py` scores against
# `PhysAD_VQA.jsonl["context"]`, the DATASET taxonomy (39 values: leakage,
# crack, stuck, unable_to_press, ...). Those vocabularies barely intersect, so
# S6.2's claim that the reward "optimises the metric the model is judged on"
# was false: a perfect score on the old term moves the reported metric not at
# all. The GT here is now the dataset `context` label, carried on the dataset
# as `gt_context`.
#
# WHICH SIMILARITY. Measured on 300 (prediction_text, true_label) pairs drawn
# from real answer rows, against 5 wrong labels each -- AUROC is "can the
# scorer tell the right label from a random wrong one", spread is
# median(correct) - median(wrong), which is what GRPO turns into advantage:
#
#   scorer                                   AUROC   spread
#   token-Dice (run #2)                      0.968    0.500
#   bert-base CLS cosine  <- eval_general    0.628    0.031   <-- DO NOT USE
#   bert-base mean-pooled cosine             0.663    0.105
#   MiniLM CLS cosine                        0.954    0.190
#   MiniLM mean-pooled cosine                0.944    0.393
#   HYBRID max(dice, calibrated MiniLM)      0.969    0.628   <-- default
#
# `eval_general.py`'s own metric -- untuned bert-base [CLS] cosine -- is the
# WORST of these and is unusable as a reward: bert-base [CLS] is strongly
# anisotropic, so every short label pair lands near 0.9 regardless of meaning
# ('leakage' vs 'manipulation failure joint misalignment' = 0.940, while
# 'leakage' vs 'leakage from tube body' = 0.917 -- the wrong answer scores
# HIGHER). A 0.031 spread would be crushed to noise by GRPO's group
# normalisation. Semantic scoring is right; bert-base is the wrong model for
# it. MiniLM is trained for cosine similarity and recovers the signal.
#
# The hybrid takes max(lexical, semantic) so an exact label restatement always
# scores 1.0 and a correct-but-reworded answer still scores well.
# `--anomaly_scorer` selects {hybrid, minilm, dice, bert}; `bert` exists only
# to reproduce the eval metric and is documented as a downgrade.
_MINILM_ID = os.environ.get("RL_SIM_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
_BERT_ID = "google-bert/bert-base-uncased"
# Calibration maps raw cosine -> [0,1]. lo/hi are the measured wrong-label and
# right-label medians for each backend, so the reward spans the usable range
# instead of the model's narrow native cone. NOTE this rescale is NOT cosmetic:
# `core = 0.5*video_level + 0.5*anomaly_type` and video_level is a 0/1 flag, so
# leaving the type term inside a 0.03-wide band would silently make the binary
# call ~30x the weight the 50/50 split says it has.
_SIM_CALIB = {"minilm": (0.16, 0.55), "bert": (0.55, 0.66)}


class _AnomalySimilarity:
    """Lazy, cached text similarity for the anomaly-type reward.

    Loaded once on first use and kept resident; embeddings are memoised by
    text, and the GT side is only 39 distinct labels, so the steady-state cost
    is one small forward pass over the unseen predictions in a group
    (~5 ms for 32 short strings, against a ~37 s optimizer step).
    """

    def __init__(self, backend: str = "hybrid"):
        self.backend = backend
        self._tok = None
        self._model = None
        self._device = "cpu"
        self._cache: Dict[str, Any] = {}
        self._warned = False

    @property
    def _needs_model(self) -> bool:
        return self.backend in ("hybrid", "minilm", "bert")

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if not self._needs_model:
            return False
        try:
            from transformers import AutoModel, AutoTokenizer
            name = _BERT_ID if self.backend == "bert" else _MINILM_ID
            self._tok = AutoTokenizer.from_pretrained(name)
            self._model = AutoModel.from_pretrained(name).eval()
            if torch.cuda.is_available():
                self._device = "cuda"
                self._model.to(self._device)
            for p in self._model.parameters():
                p.requires_grad_(False)
            logger.info("Anomaly-type similarity: %s on %s (backend=%s)",
                        name, self._device, self.backend)
            return True
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                logger.warning("Similarity model unavailable (%s: %s); "
                               "falling back to token-Dice only.",
                               type(exc).__name__, exc)
                self._warned = True
            self.backend = "dice"
            return False

    def _embed(self, texts: List[str]):
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            for i in range(0, len(missing), 64):
                chunk = missing[i:i + 64]
                batch = self._tok(chunk, return_tensors="pt", padding=True,
                                  truncation=True, max_length=128)
                batch = {k: v.to(self._device) for k, v in batch.items()}
                with torch.no_grad():
                    out = self._model(**batch)
                h = out.last_hidden_state
                if self.backend == "bert":
                    # mirror eval_general.py exactly: the [CLS] vector
                    vecs = h[:, 0, :]
                else:
                    m = batch["attention_mask"].unsqueeze(-1).float()
                    vecs = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
                vecs = vecs.float().cpu()
                for j, t in enumerate(chunk):
                    self._cache[t] = vecs[j]
        return [self._cache[t] for t in texts]

    def score(self, pred: str, gt: str) -> float:
        pred = (pred or "").strip()
        gt = (gt or "").strip()
        if not pred or not gt:
            return 0.0
        lex = _token_dice(pred, gt)
        if self.backend == "dice":
            return lex
        if not self._load():
            return lex
        try:
            a, b = self._embed([pred, gt])
            cos = float(torch.dot(a / (a.norm() + 1e-9), b / (b.norm() + 1e-9)))
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                logger.warning("Similarity scoring failed (%s: %s); using token-Dice.",
                               type(exc).__name__, exc)
                self._warned = True
            return lex
        lo, hi = _SIM_CALIB["bert" if self.backend == "bert" else "minilm"]
        sem = max(0.0, min(1.0, (cos - lo) / (hi - lo)))
        if self.backend == "hybrid":
            return max(lex, sem)
        return sem


_SIMILARITY = _AnomalySimilarity("hybrid")


def _predicted_anomaly_text(anomalies: List[Dict[str, Any]]) -> str:
    """Byte-for-byte the same string eval_general.py::_predicted_anomaly_text
    builds from a report, so the reward reads what the metric reads."""
    parts: List[str] = []
    for a in anomalies:
        if not isinstance(a, dict):
            continue
        atype = str(a.get("anomaly_type", "") or "").replace("_", " ").strip()
        asub = str(a.get("anomaly_subtype", "") or "").replace("_", " ").strip()
        text = f"{atype} {asub}".strip() if asub else atype
        if text:
            parts.append(text)
    return " ; ".join(parts) if parts else "Normal"


def _is_normal_context(gt_context: str) -> bool:
    return str(gt_context or "").strip().lower() in ("normal", "norm", "")


def _r_anomaly_type(c: str, gt_context: str) -> float:
    """Did the model name the right anomaly, judged against the DATASET label?

    GT is a single `context` string per video, so the set-vs-set F1 of run #2
    no longer applies; the predicted side is collapsed with the same
    `" ; ".join(type + subtype)` rule the evaluator uses. That collapse keeps
    S9.1 (19)'s anti-farming property without an explicit precision term:
    token-Dice divides by the token counts of BOTH sides, so appending decoy
    anomalies inflates the denominator and strictly lowers the score. Verified
    in the launch preflight (`--reward_selftest`).
    """
    pred = [p for p in _extract_anomalies(c) if isinstance(p, dict)]
    gt_normal = _is_normal_context(gt_context)

    if gt_normal:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0

    ref = str(gt_context).replace("_", " ").strip()
    # Score each predicted anomaly SEPARATELY against the single GT label,
    # then F1. Scoring the concatenation instead lets the policy farm the
    # reward: a correct answer padded with five decoys kept 0.77 of the term
    # because the semantic half still saw the right words in the blob. With
    # precision charged per anomaly the same rollout drops to ~0.4, which is
    # the S6.2 / S9.1 (19) behaviour the old dice-F1 had. 97 % of rows carry
    # exactly one anomaly, where precision == recall == the pair score, so
    # this changes nothing where nothing needs changing.
    scores = [_SIMILARITY.score(_predicted_anomaly_text([p]), ref) for p in pred]
    recall = max(scores)            # did ANY prediction name the GT label
    precision = sum(scores) / len(scores)   # are they ALL on target
    if precision + recall <= 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def reward_func(prompts, completions, **kwargs) -> List[float]:
    """
    Extra dataset columns are forwarded as kwargs by TRL.
    """
    turn_type = kwargs.get("turn_type", kwargs.get("turn_types"))
    gt_output = kwargs.get("gt_output", kwargs.get("gt_outputs"))
    last_tool = kwargs.get("last_tool", kwargs.get("last_tools"))
    gt_context = kwargs.get("gt_context", kwargs.get("gt_contexts"))

    n = len(completions)

    def _broadcast(x, default=""):
        if isinstance(x, (list, tuple)):
            return list(x)
        if x is None:
            return [default] * n
        return [x] * n

    turn_types = _broadcast(turn_type, default="answer")
    gt_outputs = _broadcast(gt_output, default="")
    last_tools = _broadcast(last_tool, default="")
    gt_contexts = _broadcast(gt_context, default="")

    rewards = []
    for completion, ttype, gt_out, lt, gt_ctx in zip(
            completions, turn_types, gt_outputs, last_tools, gt_contexts):
        c = _completion_to_text(completion)

        if ttype == "tool":
            r = (
                0.40 * _r_tool_format(c)
                + 0.30 * _r_tool_json_valid(c)
                + 0.30 * _r_tool_sequence(c, lt if lt else None)
            )
        else:
            # Gate x core. Format and CoT structure are a GATE in [0,1]: they
            # can only scale down a correct answer, never substitute for one.
            # The core is the thing we actually want -- the binary call and the
            # anomaly label. See VAD_RL.md S6.2 for the measurement behind this
            # shape, including what it does and does not change for GRPO.
            gate = 0.5 * _r_answer_format(c) + 0.5 * _r_reasoning_steps(c)
            core = (0.5 * _r_video_level(c, gt_out, gt_ctx)
                    + 0.5 * _r_anomaly_type(c, gt_ctx))
            r = gate * core

        rewards.append(float(r))
    return rewards


def _physad_key(path: Any) -> str:
    """Join key between the SFT jsonl's `input` and PhysAD_VQA.jsonl's
    `video_path`. Anchored on Phys-AD/PhysAD per S9.1 (11): a key that is only
    the basename collapses every category onto `0000.mp4`."""
    p = str(path or "").replace("/PhysAD/", "/Phys-AD/")
    if "Phys-AD/" in p:
        return p.split("Phys-AD/", 1)[1]
    return os.path.basename(p)


def load_context_map(vqa_path: str) -> Dict[str, str]:
    """video key -> dataset `context` label (the GT the evaluator scores)."""
    ctx: Dict[str, str] = {}
    if not vqa_path or not os.path.exists(vqa_path):
        logger.warning("VQA file %r not found; the anomaly-type reward will "
                       "have no ground truth and answer rounds will score on "
                       "the binary call alone.", vqa_path)
        return ctx
    with open(vqa_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            vp = e.get("video_path", "")
            c = str(e.get("context", "") or "").strip()
            if vp and c:
                ctx[_physad_key(vp)] = c
    logger.info("Context map: %d videos, %d distinct labels from %s",
                len(ctx), len(set(ctx.values())), vqa_path)
    return ctx


def build_dataset(jsonl_path: str, max_sample_frames: int, max_image_size: int,
                  max_samples: int = 0, sample_strategy: str = "stratified",
                  answer_frac: float = 0.7, seed: int = 42,
                  answer_abnormal_frac: float = 0.5,
                  context_map: Optional[Dict[str, str]] = None) -> Dataset:
    # Parse and validate first, WITHOUT touching the filesystem: applying the
    # sample cap here means a smoke test only decodes the videos it actually
    # keeps, instead of extracting frames for all 5k of them into the JPEG cache.
    parsed: List[Dict[str, Any]] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning("Skipping malformed JSON line %d: %s", lineno, e)
                continue

            gt_output = str(row.get("output", "") or "")
            if not gt_output:
                continue

            if "<tool>" in gt_output:
                turn_type = "tool"
            elif "<answer>" in gt_output:
                turn_type = "answer"
            else:
                logger.warning("Line %d: output has neither <tool> nor <answer>; skipping.", lineno)
                continue

            parsed.append({"lineno": lineno, "row": row, "turn_type": turn_type,
                           "gt_output": gt_output})

    n_all_rows = len(parsed)
    _log_composition(parsed, "SOURCE JSONL")

    if max_samples and max_samples > 0:
        if sample_strategy == "stratified":
            parsed = _stratified_sample(parsed, max_samples, answer_frac, seed,
                                        answer_abnormal_frac)
            logger.info("Stratified subsample: %d of %d rows "
                        "(answer_frac=%.2f, answer_abnormal_frac=%.2f, seed=%d).",
                        len(parsed), n_all_rows, answer_frac,
                        answer_abnormal_frac, seed)
        else:
            parsed = _limit_samples(parsed, max_samples)
            logger.warning("*** HEAD truncation: %d of %d rows. On PhysAD this "
                           "yields an all-normal, few-category set -- smoke tests "
                           "only. ***", len(parsed), n_all_rows)
        _log_composition(parsed, "RL SUBSET")
    else:
        logger.info("FULL DATASET: %d rows (no --max_samples cap).", n_all_rows)

    rows: List[Dict[str, Any]] = []
    for entry in parsed:
        lineno, row = entry["lineno"], entry["row"]

        input_spec = row.get("images", row.get("image", row.get("input", "")))
        image_paths = _collect_local_image_paths(
            input_spec,
            max_frames=max_sample_frames,
            max_image_size=max_image_size,
        )

        if not image_paths:
            logger.warning("Line %d: no valid local images found; skipping.", lineno)
            continue

        history = row.get("history", []) or []
        last_tool = _last_tool_in_history(history) or ""

        # FIX: Pass the length of image_paths so placeholders can be generated
        prompt_messages = _build_prompt_messages(row, num_images=len(image_paths))

        rows.append(
            {
                "prompt": prompt_messages,
                "images": image_paths,
                "turn_type": entry["turn_type"],
                "gt_output": entry["gt_output"],
                "last_tool": last_tool,
                "gt_context": (context_map or {}).get(
                    _physad_key(row.get("input", "")), ""),
            }
        )

    if not rows:
        raise ValueError(f"No valid rows found in {jsonl_path}")

    ds = Dataset.from_list(rows)
    ds = ds.cast_column("images", HFSequence(HFImage()))
    tool_count = sum(1 for r in rows if r["turn_type"] == "tool")
    ans_count = sum(1 for r in rows if r["turn_type"] == "answer")
    logger.info("Loaded %d rows (tool=%d, answer=%d).", len(rows), tool_count, ans_count)

    # A silent join failure here is the exact shape of the bug this run exists
    # to fix: the reward would score every answer row against "" and the
    # anomaly-type term would collapse to the binary call. Fail loudly.
    ans_rows = [r for r in rows if r["turn_type"] == "answer"]
    if ans_rows:
        joined = sum(1 for r in ans_rows if r["gt_context"])
        frac = joined / len(ans_rows)
        logger.info("gt_context joined on %d/%d answer rows (%.1f%%); "
                    "%d abnormal / %d normal.",
                    joined, len(ans_rows), 100 * frac,
                    sum(1 for r in ans_rows
                        if r["gt_context"] and not _is_normal_context(r["gt_context"])),
                    sum(1 for r in ans_rows if _is_normal_context(r["gt_context"])))
        if frac < 0.99:
            raise ValueError(
                f"Only {joined}/{len(ans_rows)} answer rows joined to a dataset "
                f"`context` label ({100 * frac:.1f}%). The anomaly-type reward "
                f"needs it; check --vqa_path and the Phys-AD/PhysAD path anchor."
            )
    return ds


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GRPO VLM training from SFT JSONL with local image paths.")
    p.add_argument("--input", required=True, help="Path to JSONL file.")
    p.add_argument("--model_id", required=True, help="Local checkpoint path or HF model id.")
    p.add_argument("--hf_repo", required=True, help="HF repo id to push to.")
    p.add_argument("--hf_token", default=None, help="HF write token; if omitted, uses your logged-in HF session if available.")
    p.add_argument("--max_sample_frames", type=int, default=8)
    p.add_argument("--max_image_size", type=int, default=512)
    p.add_argument("--frame_cache_dir", default=_FRAME_CACHE_DIR,
                   help="Where video (.mp4) inputs are extracted to JPEG frames for the dataset (PhysAD).")

    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--num_generations", type=int, default=8)
    # WHY THIS EXISTS AND WHY IT IS NOT JUST --num_generations
    #   TRL 1.3 derives generation_batch_size = per_device_train_batch_size *
    #   num_processes * steps_per_generation, and steps_per_generation defaults
    #   to gradient_accumulation_steps (grpo_config.py:899-901). So with
    #   grad_accum 8 the trainer holds 8 completions in the generation phase no
    #   matter what --num_generations says -- dropping it to 4 only splits those
    #   8 into 2 prompt groups of 4. The generation peak is unchanged.
    #   Setting this to 4 makes generation_batch_size 4 (one prompt x 4
    #   rollouts) and halves the generation-phase memory, while grad_accum 8
    #   keeps the optimizer step at 8 completions -- same update, half the peak.
    p.add_argument("--steps_per_generation", type=int, default=0,
                   help="Completions generated per generation phase, in units of "
                        "per_device_train_batch_size. 0 = TRL default "
                        "(= --grad_accum). Must divide evenly by --num_generations.")
    # RAISED from 1e-6 (VAD_RL.md S6.7). Measured: SFT at 5e-6 x 7 500 steps
    # moved the weights ||d||/||W|| = 2.7e-3 (6.4 % of params changed); RL at
    # 1e-6 x 900 steps moved them 4.2e-5 with 99.4 % of params BIT-IDENTICAL.
    # Params are bf16 with no fp32 master copy, so one ulp is ~0.4 % of a
    # weight's magnitude and a 5e-7 Adam step against |w|=2.5e-2 is 0.004 ulp
    # -- it rounds away every step, forever. Only the small-|w| tail can move,
    # which is exactly the 0.6 % that did. If this still fails to move the
    # weights, use --lora (fp32 adapters have no such floor).
    p.add_argument("--learning_rate", type=float, default=5e-6)
    p.add_argument("--warmup_ratio", type=float, default=0.03,
                   help="Run #2 had no warmup at all (warmup_ratio=None).")
    p.add_argument("--lr_scheduler_type", default="cosine",
                   help="Run #2 used HF's default linear-to-zero, which halves "
                        "the effective lr over the run. cosine holds it up longer.")
    p.add_argument("--lora", action="store_true",
                   help="Train LoRA adapters instead of full parameters. The "
                        "adapters are fp32, so the bf16 rounding floor that "
                        "stalled runs #1/#2 cannot apply; TRL also derives the "
                        "reference policy by disabling adapters, which frees "
                        "the ~16.3 GB the frozen ref model otherwise holds.")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--vqa_path",
                   default="/u/qilong/anomaly_detect/datasets/vqa_data/PhysAD_VQA.jsonl",
                   help="Dataset VQA jsonl supplying the `context` label that the "
                        "anomaly-type reward and eval_general.py both score against.")
    p.add_argument("--anomaly_scorer",
                   choices=["hybrid", "minilm", "dice", "bert"], default="hybrid",
                   help="How the anomaly-type reward compares predicted text to "
                        "the GT label. 'bert' reproduces eval_general.py's "
                        "untuned bert-base [CLS] cosine and is a MEASURED "
                        "DOWNGRADE (AUROC 0.628, spread 0.031) -- for "
                        "comparison only. See VAD_RL.md S6.7.")
    p.add_argument("--reward_selftest", action="store_true",
                   help="Score a set of synthetic rollouts through reward_func "
                        "and exit. Run this after any reward edit (S9.1 (20)).")
    # Answer-round GT outputs reach ~2.8k tokens (6-step reasoning trace +
    # anomalies JSON). A 1024 cap truncates the completion before </answer>,
    # so _extract_answer_json returns None and the accuracy/format rewards are
    # always ~0 for answer turns. 3072 covers the observed max with margin.
    p.add_argument("--max_completion_length", type=int, default=3072)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--loss_type", choices=["grpo", "dr_grpo", "dapo", "bnpo"], default="dapo")

    # WHY THE DEFAULT IS 8-BIT ADAM AND NOT torch's fp32 AdamW
    #   Full-parameter GRPO on an 8B policy does not fit one H200 (140 GB) with
    #   fp32 AdamW. Job 21602579 OOM'd at step 0/900 with 136.8 GB resident:
    #     policy bf16 16 GB + frozen ref model (beta>0) 16 GB
    #     + grads bf16 16 GB + AdamW fp32 moments 2x4 bytes x 8B = 64 GB
    #   = 112 GB static, before a single activation. adamw_bnb_8bit block-wise
    #   quantises the two moments to 1 byte each -> 16 GB, freeing ~48 GB and
    #   putting the static footprint at ~64 GB.
    #
    #   Chosen over "adafactor" (which would free slightly more) because
    #   Adafactor replaces AdamW's per-parameter second moment with a rank-1
    #   factorisation AND drops the first moment entirely under HF's default
    #   (beta1=None). GRPO gradients are high-variance -- they come from 8
    #   sampled rollouts scored by rule-based rewards -- and momentum is what
    #   smooths that. 8-bit Adam keeps the exact AdamW update rule and is
    #   empirically near-lossless, so it costs memory only, not optimisation
    #   quality.
    p.add_argument("--optim", default="adamw_bnb_8bit",
                   help="HF optimizer name. Default adamw_bnb_8bit (needs "
                        "bitsandbytes). Use adamw_torch to restore fp32 AdamW "
                        "-- that needs >140 GB and will OOM on one H200.")

    p.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--logging_steps", type=int, default=10,
                   help="Log reward/loss every N optimizer steps. The old default (100) "
                        "meant a short GRPO run produced no reward curve at all.")
    p.add_argument("--output_dir", default=None,
                   help="Checkpoint + Hub-staging dir. Defaults to "
                        "$CKPT_BASE/<repo> (NVMe, set by env_common.sh).")
    p.add_argument("--save_steps", type=int, default=0,
                   help="0 (default) = NO local checkpoints; the only artifact is the final push "
                        "to the Hub. Set >0 to also write a resumable checkpoint every N steps to "
                        "$CKPT_BASE on NVMe (~80 GB each) for --resume.")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the newest checkpoint in --output_dir if one exists.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataloader_num_workers", type=int, default=0)
    p.add_argument("--max_samples", type=int, default=0,
                   help="Cap the number of training rows. 0 = use all. A full pass is "
                        "~545 h, so any real run sets this. ~900 for a 48 h job with "
                        "--answer_frac 0.7 (answer rounds generate up to 3072 tokens "
                        "vs a tool round's ~192, so they dominate the wall clock).")
    p.add_argument("--sample_strategy", choices=["stratified", "head"], default="stratified",
                   help="How --max_samples is drawn. 'stratified' balances over "
                        "(object category x normal/abnormal) and samples whole videos; "
                        "'head' keeps the first N rows -- PhysAD_VQA_sft.jsonl is sorted "
                        "normal-then-abnormal, so 'head' gives an ALL-NORMAL set and RL "
                        "collapses to 'never report an anomaly'. Smoke tests only.")
    p.add_argument("--answer_abnormal_frac", type=float, default=0.5,
                   help="Fraction of the ANSWER budget drawn from abnormal videos. "
                        "0.5 = label-balanced. Raise it to trade class balance for "
                        "more gradient-producing rows; normal videos go zero-advantage "
                        "as soon as the policy is right about them.")
    p.add_argument("--answer_frac", type=float, default=0.7,
                   help="Fraction of --max_samples spent on answer rounds (stratified "
                        "only). Tool rounds are near-saturated after SFT, so their GRPO "
                        "groups have ~zero reward variance and contribute no gradient; "
                        "0.7 keeps enough of them to hold the protocol without burning "
                        "the budget on format rewards.")
    return p



def _default_output_dir(hf_repo: str, save_steps: int) -> str:
    """Where the Hub push is staged from.

    Default (save_steps=0, no intermediate checkpoints): $JOB_STAGE on
    node-local /tmp -- ephemeral, reaped with the job, on no quota. Trainer has
    to materialise weights on disk before uploading them, so a staging dir is
    unavoidable, but nothing persists locally; the only lasting artifact is the
    final Hub push.

    Only with --save_steps > 0 do checkpoints go to $CKPT_BASE on NVMe, where
    they survive a job kill for --resume (~80 GB each, ~161 GB transiently).
    """
    if save_steps > 0:
        base = os.environ.get("CKPT_BASE")
        if base:
            return os.path.join(base, (hf_repo or "grpo_run").replace("/", "__"))
    return os.environ.get("JOB_STAGE") or os.path.join(
        os.environ.get("TMPDIR", "/tmp"), "grpo_stage")


def _latest_checkpoint(output_dir: str) -> Optional[str]:
    ckpts = sorted(Path(output_dir).glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
    return str(ckpts[-1]) if ckpts else None

def _preflight_optimizer(optim: str) -> None:
    """
    Fail in the first second, not after a 5-minute model load.

    HF Trainer only resolves the optimizer once training starts, so a missing
    bitsandbytes surfaces long after the checkpoint download and dataset build.
    """
    if not optim.endswith("_bnb_8bit"):
        return
    try:
        import bitsandbytes  # noqa: F401
        from bitsandbytes.optim import AdamW8bit  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"--optim {optim} needs bitsandbytes, which failed to import: "
            f"{type(exc).__name__}: {exc}\n"
            "  Install it:  pip install bitsandbytes\n"
            "  Or fall back with --optim adamw_torch -- but note fp32 AdamW\n"
            "  needs ~112 GB static for an 8B policy and OOMs on one H200."
        ) from exc
    logger.info("Optimizer: %s (bitsandbytes %s)", optim, bitsandbytes.__version__)


_WEIGHT_PROBE_HINTS = ("layers.0.self_attn.q_proj", "layers.17.mlp.gate_proj",
                       "layers.35.mlp.up_proj", "lm_head")


def _probe_params(model) -> List[Tuple[str, Any]]:
    out = []
    for name, p in model.named_parameters():
        if any(h in name for h in _WEIGHT_PROBE_HINTS) and p.dim() == 2:
            out.append((name, p))
    return out[:6]


def _snapshot_weights(model) -> Dict[str, Any]:
    try:
        return {n: p.detach().float().cpu().clone() for n, p in _probe_params(model)}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not snapshot weights (%s); the movement guard is "
                       "disabled for this run.", type(exc).__name__)
        return {}


def _report_weight_movement(model, ref: Dict[str, Any]) -> Optional[float]:
    if not ref:
        return None
    try:
        num = 0.0
        den = 0.0
        for name, p in model.named_parameters():
            if name not in ref:
                continue
            cur = p.detach().float().cpu()
            a = ref[name]
            if cur.shape != a.shape:
                continue
            d = cur - a
            same = float((cur == a).float().mean()) * 100.0
            logger.info("  [weights] %-62s unchanged %6.3f%%  ||d||/||W|| %.3e",
                        name[:62], same,
                        d.norm().item() / (a.norm().item() + 1e-12))
            num += d.pow(2).sum().item()
            den += a.pow(2).sum().item()
        return (num / den) ** 0.5 if den > 0 else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Weight-movement report failed (%s).", type(exc).__name__)
        return None


def _reward_selftest() -> None:
    """Every reward edit must survive malformed output and must not be farmable
    (S9.1 (19)(20)). This scores hand-built rollouts and prints the table."""
    def ans(anoms, think=True, trace=True, extra=""):
        body = {"reasoning_trace": (" ".join(f"###{s}: ok" for s in
                                             ["observation", "expectation", "comparison",
                                              "causation", "classification", "severity"])
                                    if trace else "no markers"),
                "anomalies": anoms, "overall_confidence": 0.9, "summary": "s"}
        t = "<think>t</think> " if think else ""
        return f"{t}<answer>{json.dumps(body)}</answer>{extra}"

    GT = "leakage"
    one = [{"anomaly_type": "material_anomaly", "anomaly_subtype": "leakage from tube body"}]
    cases = [
        ("abnormal, exact label",            ans([{"anomaly_type": "leakage", "anomaly_subtype": "leakage"}]), GT),
        ("abnormal, correct + reworded",     ans(one), GT),
        ("abnormal, wrong label",            ans([{"anomaly_type": "manipulation_failure", "anomaly_subtype": "joint misalignment"}]), GT),
        ("abnormal, correct + 5 decoys",     ans(one + [{"anomaly_type": f"decoy{i}", "anomaly_subtype": f"junk{i}"} for i in range(5)]), GT),
        ("abnormal, 6 spammed labels",       ans([{"anomaly_type": t, "anomaly_subtype": t} for t in
                                                  ["leakage", "crack", "stuck", "jam", "loose", "vibration"]]), GT),
        ("abnormal, missed entirely",        ans([]), GT),
        ("abnormal, no CoT markers",         ans(one, trace=False), GT),
        ("normal, correct",                  ans([]), "normal"),
        ("normal, false alarm",              ans(one), "normal"),
        ("MALFORMED: empty",                 "", GT),
        ("MALFORMED: no tags",               "just text", GT),
        ("MALFORMED: non-JSON answer",       "<answer>{not json</answer>", GT),
        ("MALFORMED: anomalies a string",    '<answer>{"anomalies": "yes"}</answer>', GT),
        ("MALFORMED: null entries",          '<answer>{"anomalies": [null, null]}</answer>', GT),
        ("MALFORMED: trace is an int",       '<answer>{"anomalies": [], "reasoning_trace": 7}</answer>', GT),
        ("MALFORMED: bare list",             "<answer>[1,2,3]</answer>", GT),
    ]
    print(f"\n  reward self-test  (scorer = {_SIMILARITY.backend})\n")
    print(f"  {'rollout':<34} {'reward':>8}")
    print("  " + "-" * 44)
    vals = {}
    for label, comp, gt in cases:
        r = reward_func([None], [comp], turn_type=["answer"], gt_output=[""],
                        last_tool=[""], gt_context=[gt])[0]
        vals[label] = r
        print(f"  {label:<34} {r:>8.3f}")
    print("  " + "-" * 44)
    ok = True
    def check(cond, msg):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
        ok = ok and cond
    check(vals["abnormal, correct + 5 decoys"] < vals["abnormal, correct + reworded"],
          "padding a correct answer with decoys costs reward (S9.1 (19))")
    check(vals["abnormal, 6 spammed labels"] < vals["abnormal, exact label"],
          "spamming common labels scores below a real answer (S9.1 (19))")
    check(vals["abnormal, missed entirely"] == 0.0, "a missed anomaly scores 0")
    check(vals["normal, false alarm"] == 0.0, "a false alarm scores 0")
    check(vals["abnormal, wrong label"] < vals["abnormal, correct + reworded"],
          "a wrong label scores below a correct one")
    check(all(isinstance(vals[k], float) and vals[k] == vals[k]
              for k in vals if k.startswith("MALFORMED")),
          "no malformed output raises or returns NaN (S9.1 (20))")
    print()
    if not ok:
        raise SystemExit("reward self-test FAILED")
    print("  reward self-test passed.\n")


def main() -> None:
    args = get_parser().parse_args()

    global _SIMILARITY
    _SIMILARITY = _AnomalySimilarity(args.anomaly_scorer)
    if args.anomaly_scorer == "bert":
        logger.warning("--anomaly_scorer bert: reproduces eval_general.py's "
                       "bert-base [CLS] cosine, measured AUROC 0.628 / spread "
                       "0.031 against hybrid's 0.969 / 0.628. Expect little to "
                       "no advantage from the anomaly-type term.")

    # Before anything expensive: no model download, no dataset build.
    if args.reward_selftest:
        _reward_selftest()
        return

    _preflight_optimizer(args.optim)
    if not args.output_dir:
        args.output_dir = _default_output_dir(args.hf_repo, args.save_steps)
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info("Checkpoint / Hub-staging dir: %s", args.output_dir)

    global _FRAME_CACHE_DIR
    _FRAME_CACHE_DIR = args.frame_cache_dir

    logger.info("Loading processor: %s", args.model_id)
    proc_kwargs: Dict[str, Any] = {}
    if args.hf_token:
        proc_kwargs["token"] = args.hf_token
    if args.trust_remote_code:
        proc_kwargs["trust_remote_code"] = True
    processor = AutoProcessor.from_pretrained(args.model_id, **proc_kwargs)

    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    context_map = load_context_map(args.vqa_path)

    logger.info("Building dataset...")
    dataset = build_dataset(args.input, args.max_sample_frames, args.max_image_size,
                            args.max_samples, args.sample_strategy,
                            args.answer_frac, args.seed, args.answer_abnormal_frac,
                            context_map=context_map)

    grpo_kwargs: Dict[str, Any] = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        bf16=True,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        beta=args.beta,
        loss_type=args.loss_type,
        scale_rewards=True,
        save_strategy="steps" if args.save_steps > 0 else "no",
        save_steps=args.save_steps if args.save_steps > 0 else 500,
        save_total_limit=1,
        logging_steps=args.logging_steps,
        report_to="none",
        remove_unused_columns=False,
        optim=args.optim,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=args.dataloader_num_workers,
        seed=args.seed,
        use_cache=False,
        push_to_hub=True,
        hub_model_id=args.hf_repo,
        hub_token=args.hf_token,
        hub_strategy="end",
        # MUST be "dtype", NOT "torch_dtype" -- this is what made every GRPO run
        # OOM (jobs 21602579 / 21621082 / 21622631 / 21658294). TRL routes
        # model_init_kwargs through trainer/utils.py::create_model_from_path,
        # which reads ONLY `dtype` and DEFAULTS IT TO "float32":
        #
        #     dtype = kwargs.get("dtype", "float32")      # trl/trainer/utils.py:1011
        #
        # It then puts that float32 into kwargs and calls from_pretrained. There,
        # `torch_dtype` is only a fallback -- `dtype = dtype if dtype is not None
        # else torch_dtype` -- so TRL's injected float32 WINS and the bf16 request
        # is silently discarded. No warning is emitted.
        #
        # Measured by rl_memprobe.py (job 21659318) on the exact config:
        #     policy    8.767 B params  torch.float32  32.66 GB
        #     ref_model 8.767 B params  torch.float32  32.66 GB
        #     after GRPOTrainer init: 65.32 GB allocated, before a single activation
        #
        # With fp32 grads on top (32.66) and 8-bit Adam moments (~17.5) that is
        # ~115 GB static on a 139.8 GB H200, leaving ~25 GB -- which any prompt
        # past ~6 k tokens exhausts. That is why the three activation-side fixes
        # (frame resize, 8-bit Adam, generation batch 4) each landed on the same
        # 137.5 GB: none of them touched the term that was actually large.
        #
        # As bf16 the same three terms are 16.33 x 3 = 49 GB instead of 98 GB.
        # Do not "restore" torch_dtype here; under TRL it is a no-op.
        model_init_kwargs={
            "dtype": torch.bfloat16,
        },
    )

    # Only pass it when set: TRL rejects generation_batch_size and
    # steps_per_generation being configured together, and leaving it unset
    # keeps the historical default (= gradient_accumulation_steps).
    if args.steps_per_generation > 0:
        grpo_kwargs["steps_per_generation"] = args.steps_per_generation
        gen_bs = args.steps_per_generation * args.batch_size
        groups_per_gen = gen_bs // args.num_generations
        # An optimizer step consumes grad_accum micro-batches of batch_size.
        groups_per_step = max(1, (args.grad_accum * args.batch_size) // args.num_generations)
        logger.info("generation_batch_size = %d (steps_per_generation %d x "
                    "batch_size %d); %d prompt group(s) of %d rollouts; "
                    "%d group(s) per OPTIMIZER step.",
                    gen_bs, args.steps_per_generation, args.batch_size,
                    groups_per_gen, args.num_generations, groups_per_step)
        # THE run #2 BUG (VAD_RL.md S6.7 / S9.1). With grad_accum == num_
        # generations the optimizer step sees exactly ONE prompt, so whenever
        # that single group's rollouts all score alike the entire step is a
        # null update -- 498 of 900 steps (55.3 %) in run #2, confirmed by
        # grad_norm 4.05 on all-live logging windows vs 0.015 on all-dead ones.
        # `frac_reward_zero_std` is then literally the fraction of dead steps.
        if groups_per_step < 2:
            logger.warning(
                "ONE prompt group per optimizer step (grad_accum %d x batch_size "
                "%d = num_generations %d). This is the run #2 configuration: "
                "every group with uniform rewards kills a whole step. Raise "
                "--grad_accum (and --steps_per_generation with it) to at least "
                "%d so a step aggregates several groups.",
                args.grad_accum, args.batch_size, args.num_generations,
                4 * args.num_generations)
        expected_dead = 0.553 ** groups_per_step
        logger.info("Expected null-gradient steps at run #2's per-group rate: "
                    "%.1f%% (run #2 measured 55.3%% at 1 group/step).",
                    100 * expected_dead)

    if args.trust_remote_code:
        grpo_kwargs["model_init_kwargs"]["trust_remote_code"] = True

    grpo_config = GRPOConfig(**grpo_kwargs)

    peft_config = None
    if args.lora:
        try:
            from peft import LoraConfig
        except ImportError as exc:
            raise SystemExit(
                "--lora needs peft:  pip install peft"
            ) from exc
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            # Language-side projections only. The vision tower is frozen either
            # way and adapting it would change what the SFT'd policy sees.
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        )
        logger.info("LoRA: r=%d alpha=%d dropout=%.2f on %s",
                    args.lora_r, args.lora_alpha, args.lora_dropout,
                    ",".join(peft_config.target_modules))
        logger.info("LoRA adapters train in fp32, so the bf16 rounding floor "
                    "that stalled runs #1/#2 does not apply; TRL derives the "
                    "reference policy by disabling adapters (no 16.3 GB ref "
                    "model).")

    logger.info("Creating GRPOTrainer...")
    trainer = GRPOTrainer(
        model=args.model_id,
        reward_funcs=reward_func,
        args=grpo_config,
        train_dataset=dataset,
        processing_class=processor,
        peft_config=peft_config,
    )

    if hasattr(trainer.model, "config") and hasattr(trainer.model.config, "use_cache"):
        trainer.model.config.use_cache = False

    resume_ckpt = _latest_checkpoint(args.output_dir) if args.resume else None
    if args.resume:
        logger.info("Resuming from %s", resume_ckpt or "(no checkpoint found; fresh start)")

    # THE GUARD (VAD_RL.md S6.7). Runs #1 and #2 both exited 0, pushed 17.5 GB
    # of weights and were the SFT model to within bf16 rounding -- 99.4 % of
    # parameters bit-identical. Nothing in the loss, the reward or the exit
    # code said so. Snapshot a few representative tensors now and report how
    # far they actually moved at the end; anything below ~1e-3 means the run
    # trained nothing, regardless of what the curves looked like.
    _w_ref = _snapshot_weights(trainer.model)

    logger.info("Starting training...")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    moved = _report_weight_movement(trainer.model, _w_ref)
    if moved is not None and moved < 1e-3:
        logger.warning(
            "*** WEIGHTS BARELY MOVED: ||d||/||W|| = %.3e (< 1e-3). This run is "
            "the initial policy with extra steps -- the same outcome as RL runs "
            "#1 (2.9e-5) and #2 (4.2e-5). Do NOT spend an evaluation slot on it. "
            "Raise --learning_rate or switch to --lora. ***", moved)
    elif moved is not None:
        logger.info("Weight movement ||d||/||W|| = %.3e (SFT over 7 500 steps "
                    "was 2.7e-3).", moved)

    logger.info("Pushing model and processor to Hub: %s", args.hf_repo)
    trainer.push_to_hub(commit_message="Completed GRPO VLM training", token=args.hf_token)

    logger.info("Done.")


if __name__ == "__main__":
    main()
    