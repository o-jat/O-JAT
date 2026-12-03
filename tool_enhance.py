import argparse
import json
import logging
import math
import os
import os.path as osp
import shutil
from pathlib import Path
from typing import Any, List
import numpy as np
import torch
from datasets import Dataset
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
DEFAULT_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _evenly_sample(items, n):
    items = list(items)
    if n <= 0 or len(items) <= n:
        return items
    if n == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def _even_indices(total: int, n: int) -> List[int]:
    if total <= 0:
        return []
    if n <= 0 or total <= n:
        return list(range(total))
    if n == 1:
        return [total // 2]
    return sorted({round(i * (total - 1) / (n - 1)) for i in range(n)})


def _load_frames_from_video(
    video_path: str, sample_interval: int, max_frames: int
) -> List[Any]:
    if not HAS_CV2:
        logger.warning("cv2 unavailable; cannot decode video %s", video_path)
        return []
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > 0:
        want = _even_indices(total, max_frames)
        frames, idx, wi = ([], 0, 0)
        while wi < len(want):
            ret, fr = cap.read()
            if not ret:
                break
            if idx == want[wi]:
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                wi += 1
            idx += 1
        cap.release()
        if frames:
            return frames
        cap = cv2.VideoCapture(video_path)
    raw, idx = ([], 0)
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        if idx % max(1, sample_interval) == 0:
            raw.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return _evenly_sample(raw, max_frames)


def load_frames(path: str, sample_interval: int, max_frames: int) -> List[Any]:
    if osp.isfile(path) and Path(path).suffix.lower() in VIDEO_EXTS:
        return _load_frames_from_video(path, sample_interval, max_frames)
    if not osp.isdir(path):
        logger.warning("Frames path not found: %s", path)
        return []
    files = []
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        files.extend(Path(path).glob(f"*{ext}"))
        files.extend(Path(path).glob(f"*{ext.upper()}"))
    files = sorted(set(files))
    files = [files[i] for i in _even_indices(len(files), max_frames)]
    frames = []
    for p in files:
        if HAS_CV2:
            img = cv2.imread(str(p))
            if img is None:
                continue
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            frames.append(np.array(Image.open(p).convert("RGB")))
    return frames


def _vision_token_upper_bound(
    max_frames: int, max_image_size: int, merge: int, patch: int
) -> int:
    cell = max(1, patch * merge)
    per_frame = (max_image_size // cell) ** 2 + 2
    return max_frames * per_frame


def load_track_rows(data_path: str, tool_filter: str, max_samples: int) -> List[dict]:
    rows = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    n_all = len(rows)
    tools_present = sorted({str(r.get("tool")) for r in rows})
    if tool_filter:
        rows = [r for r in rows if r.get("tool") == tool_filter]
    logger.info("Corpus: %d of %d rows have tool == %r.", len(rows), n_all, tool_filter)
    if not rows:
        raise SystemExit(
            f"No rows with tool == {tool_filter!r} in {data_path}. Tools present in the file: {tools_present} -- check --data_path / --tool_filter."
        )
    missing = [r for r in rows if not r.get("output") or not r.get("input")]
    if missing:
        logger.warning(
            "Dropping %d rows with an empty 'output' or 'input'.", len(missing)
        )
        rows = [r for r in rows if r.get("output") and r.get("input")]
    if max_samples and max_samples > 0 and (len(rows) > max_samples):
        logger.warning(
            "*** SMOKE MODE: --max_samples caps training at %d of %d rows. ***",
            max_samples,
            len(rows),
        )
        rows = rows[:max_samples]
    else:
        logger.info("FULL DATASET: %d training rows.", len(rows))
    return rows


def filter_by_length(rows, tokenizer, max_seq_len, vision_tokens):
    budget = max_seq_len - vision_tokens - 48
    if budget <= 0:
        raise SystemExit(
            f"--max_seq_len {max_seq_len} leaves no room for text: the vision budget alone is {vision_tokens} tokens. Raise --max_seq_len or lower --max_frames / --max_image_size."
        )
    keep, lens = ([], [])
    for r in rows:
        n = len(
            tokenizer(
                r["system"] + r["instruction"] + r["output"], add_special_tokens=False
            ).input_ids
        )
        lens.append(n + vision_tokens)
        if n <= budget:
            keep.append(r)
    lens.sort()

    def q(p):
        return lens[min(int(p * len(lens)), len(lens) - 1)]

    logger.info(
        "Sequence length (text + %d vision tokens): median %d  p90 %d  p99 %d  max %d",
        vision_tokens,
        q(0.5),
        q(0.9),
        q(0.99),
        lens[-1],
    )
    dropped = len(rows) - len(keep)
    if dropped:
        logger.warning(
            "Dropped %d of %d rows (%.2f%%) longer than --max_seq_len %d.",
            dropped,
            len(rows),
            100 * dropped / len(rows),
            max_seq_len,
        )
    else:
        logger.info(
            "All %d rows fit in --max_seq_len %d; nothing dropped, nothing truncated.",
            len(rows),
            max_seq_len,
        )
    return keep


class TrackCollator:

    def __init__(
        self, processor, sample_interval, max_frames, max_image_size, max_seq_len
    ):
        self.processor = processor
        self.sample_interval = sample_interval
        self.max_frames = max_frames
        self.max_image_size = max_image_size
        self.max_seq_len = max_seq_len

    def _pil_frames(self, item):
        frames = []
        for arr in load_frames(item["input"], self.sample_interval, self.max_frames):
            img = Image.fromarray(arr)
            if self.max_image_size and self.max_image_size > 0:
                img.thumbnail(
                    (self.max_image_size, self.max_image_size), Image.Resampling.LANCZOS
                )
            frames.append(img)
        return frames

    @staticmethod
    def _messages(item, pil_frames, include_output):
        msgs = []
        if item.get("system"):
            msgs.append(
                {
                    "role": "system",
                    "content": [{"type": "text", "text": item["system"]}],
                }
            )
        user = [{"type": "image", "image": img} for img in pil_frames]
        if item.get("instruction"):
            user.append({"type": "text", "text": item["instruction"]})
        msgs.append({"role": "user", "content": user})
        if include_output:
            msgs.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": item["output"]}],
                }
            )
        return msgs

    def _encode(self, messages_list, images_list, add_generation_prompt=False):
        texts = [
            self.processor.apply_chat_template(
                m, tokenize=False, add_generation_prompt=add_generation_prompt
            )
            for m in messages_list
        ]
        flat = [img for imgs in images_list for img in imgs]
        return self.processor(
            text=texts,
            images=flat if flat else None,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )

    def __call__(self, features):
        full_msgs, pre_msgs, imgs = ([], [], [])
        for item in features:
            frames = self._pil_frames(item)
            if not frames:
                raise RuntimeError(
                    f"No frames decoded from {item.get('input')!r}. Training on a text-only row would silently teach the model to hallucinate state changes without looking at the video."
                )
            imgs.append(frames)
            full_msgs.append(self._messages(item, frames, True))
            pre_msgs.append(self._messages(item, frames, False))
        full = self._encode(full_msgs, imgs, add_generation_prompt=False)
        prefix = self._encode(pre_msgs, imgs, add_generation_prompt=True)
        pad_side = self.processor.tokenizer.padding_side
        labels = full["input_ids"].clone()
        seq_len = full["input_ids"].shape[1]
        for i in range(len(features)):
            pre_len = int(prefix["attention_mask"][i].sum())
            full_len = int(full["attention_mask"][i].sum())
            f_off = seq_len - full_len if pad_side == "left" else 0
            p_off = prefix["input_ids"].shape[1] - pre_len if pad_side == "left" else 0
            a = full["input_ids"][i, f_off : f_off + pre_len]
            b = prefix["input_ids"][i, p_off : p_off + pre_len]
            if not torch.equal(a, b):
                bad = int((a != b).nonzero()[0]) if (a != b).any() else -1
                raise RuntimeError(
                    f"Prompt/completion misalignment on {features[i].get('input')!r}: the prefix encoding diverges from the full encoding at token {bad} of {pre_len}. The chat template is not concatenative for this input; fix the collator before training."
                )
            labels[i, : f_off + pre_len] = -100
            labels[i, f_off + full_len :] = -100
            if int((labels[i] != -100).sum()) == 0:
                raise RuntimeError(
                    f"Zero supervised tokens for {features[i].get('input')!r} (prefix {pre_len}, full {full_len}, cap {self.max_seq_len}). The completion was truncated away entirely -- raise --max_seq_len or re-run the length filter."
                )
        if seq_len >= self.max_seq_len:
            logger.warning(
                "A sample hit the --max_seq_len %d cap; its target was truncated. The length filter should have removed it.",
                self.max_seq_len,
            )
        full["labels"] = labels
        return full


LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def attach_lora(model, r, alpha, dropout):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
    )
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    elif hasattr(model, "get_input_embeddings"):
        model.get_input_embeddings().register_forward_hook(
            lambda _m, _i, out: out.requires_grad_(True)
        )
    trainable = sum((p.numel() for p in model.parameters() if p.requires_grad))
    total = sum((p.numel() for p in model.parameters()))
    logger.info(
        "LoRA r=%d alpha=%d dropout=%.2f on %s",
        r,
        alpha,
        dropout,
        ",".join(LORA_TARGETS),
    )
    logger.info(
        "Trainable: %s params (%.3f %% of %s), fp32 -> %.2f GB (weights+grads+Adam)",
        f"{trainable:,}",
        100 * trainable / total,
        f"{total:,}",
        trainable * 4 * 4 / 1000000000.0,
    )
    if trainable == 0:
        raise SystemExit(
            "LoRA attached 0 trainable parameters -- target_modules matched nothing. Check the module names for this model."
        )
    return model


def lora_movement(model):
    ratios = []
    for name, mod in model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            continue
        try:
            key = next(iter(mod.lora_A.keys()))
            A = mod.lora_A[key].weight.detach().float()
            B = mod.lora_B[key].weight.detach().float()
            W = mod.base_layer.weight.detach().float()
            scale = mod.scaling[key]
            delta = B @ A * scale
            wn = torch.linalg.norm(W).item()
            if wn > 0:
                ratios.append((name, torch.linalg.norm(delta).item() / wn))
        except Exception:
            continue
    if not ratios:
        return None
    vals = sorted((v for (_, v) in ratios))
    med = vals[len(vals) // 2]
    logger.info(
        "LoRA movement ||BA*s||/||W|| over %d adapted layers: median %.3e  min %.3e  max %.3e",
        len(vals),
        med,
        vals[0],
        vals[-1],
    )
    return med


def _pick_export_dir(preferred: str, need_gb: float, fallback: str) -> str:
    for cand in (preferred, fallback):
        if not cand:
            continue
        base = cand
        while base and (not osp.isdir(base)):
            base = osp.dirname(base)
        try:
            free_gb = shutil.disk_usage(base or "/").free / 1000000000.0
        except OSError:
            continue
        if free_gb >= need_gb:
            logger.info("Merge staging dir: %s (%.0f GB free)", cand, free_gb)
            return cand
        logger.warning(
            "Skipping merge staging dir %s: only %.0f GB free, need %.0f.",
            cand,
            free_gb,
            need_gb,
        )
    raise SystemExit(
        f"No staging dir with {need_gb:.0f} GB free (tried {preferred}, {fallback})."
    )


HUB_BASE_MODEL = "Qwen/Qwen3-VL-32B-Instruct"


def _fix_adapter_card(adapter_dir: str, model_id: str) -> None:
    card = osp.join(adapter_dir, "README.md")
    try:
        with open(card, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        text = ""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        body = text[end + 4 :] if end != -1 else ""
    else:
        body = text
    front = f"---\nbase_model: {HUB_BASE_MODEL}\nlibrary_name: peft\npipeline_tag: image-text-to-text\ntags:\n- lora\n- peft\n- transformers\n- qwen3-vl\n---\n"
    note = f"\n<!-- trained against {model_id}; `base_model` above is the Hub id of the same weights so the card validates. -->\n"
    with open(card, "w", encoding="utf-8") as fh:
        fh.write(front + note + body)
    from huggingface_hub import ModelCard

    ModelCard.load(card).validate(repo_type="model")
    logger.info(
        "Adapter model card rewritten and validated (base_model=%s).", HUB_BASE_MODEL
    )


def push_folder(api, folder: str, repo_id: str, token: str, message: str) -> None:
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, token=token)
    logger.info("Uploading %s -> https://huggingface.co/%s", folder, repo_id)
    api.upload_folder(
        folder_path=folder,
        repo_id=repo_id,
        repo_type="model",
        token=token,
        commit_message=message,
    )
    files = api.list_repo_files(repo_id=repo_id, token=token)
    weights = [f for f in files if f.endswith((".safetensors", ".bin"))]
    if not weights:
        raise SystemExit(
            f"Upload to {repo_id} reported success but the repo holds no weight file. Files: {files}"
        )
    logger.info(
        "Verified %s: %d weight file(s), e.g. %s", repo_id, len(weights), weights[0]
    )


def _report_leftovers(output_dir: str) -> None:
    try:
        ckpts = sorted((c for c in Path(output_dir).glob("checkpoint-*") if c.is_dir()))
        if not ckpts:
            return
        gb = (
            sum((f.stat().st_size for c in ckpts for f in c.rglob("*") if f.is_file()))
            / 1000000000.0
        )
        logger.info(
            "Both artifacts are on the Hub. %d resumable LoRA checkpoint(s) (%.1f GB) remain in %s -- delete them once you are happy with the push: rm -rf %s",
            len(ckpts),
            gb,
            output_dir,
            output_dir,
        )
    except OSError:
        pass


def build_parser():
    p = argparse.ArgumentParser(
        description="LoRA SFT of Qwen3-VL-32B on the track state-change corpus"
    )
    p.add_argument(
        "--model_id",
        type=str,
        default=DEFAULT_MODEL,
        help="Local path or Hub id of the base model.",
    )
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument(
        "--tool_filter",
        type=str,
        default="track",
        help="Keep only rows with this `tool`.",
    )
    p.add_argument(
        "--hf_repo",
        type=str,
        default="QiLong26/Qwen3-VL-32B-stage2-SFT",
        help="Repo for the MERGED full model.",
    )
    p.add_argument(
        "--adapter_repo", type=str, default=None, help="Repo for the LoRA adapter."
    )
    p.add_argument("--hf_token", type=str, default=os.environ.get("HF_TOKEN", ""))
    p.add_argument(
        "--sample_interval",
        type=int,
        default=25,
        help="Fallback stride, used only when cv2 cannot read a container's frame count.",
    )
    p.add_argument("--max_frames", type=int, default=8)
    p.add_argument("--max_image_size", type=int, default=512)
    p.add_argument("--max_seq_len", type=int, default=16384, help="Hard cap.")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch_size", type=int, default=1, help="Keep at 1.")
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument(
        "--learning_rate",
        type=float,
        default=0.0001,
        help="LoRA learning rate.",
    )
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument(
        "--save_steps",
        type=int,
        default=200,
        help="A LoRA checkpoint is ~3 GB, not 80, so checkpointing is cheap here -- leave it on.",
    )
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--dataloader_num_workers", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--attn_implementation",
        type=str,
        default="sdpa",
        choices=["sdpa", "eager", "flash_attention_2"],
        help="flash_attn is NOT installed in the tubeletgraph env; sdpa is the memory-safe default.",
    )
    p.add_argument(
        "--no_merge",
        action="store_true",
        help="Push only the adapter, skip the 67 GB merged model.",
    )
    p.add_argument(
        "--selftest",
        action="store_true",
        help="Build real batches with the real processor and print the shapes and mask statistics.",
    )
    p.add_argument("--selftest_n", type=int, default=4)
    return p


def run_selftest(args, processor, rows, vision_tokens):
    logger.info("=== SELFTEST: %d rows through the real collator ===", args.selftest_n)
    collator = TrackCollator(
        processor,
        args.sample_interval,
        args.max_frames,
        args.max_image_size,
        args.max_seq_len,
    )
    idxs = np.linspace(0, len(rows) - 1, num=min(args.selftest_n, len(rows))).astype(
        int
    )
    tok = processor.tokenizer
    for k, i in enumerate(idxs):
        batch = collator([rows[int(i)]])
        ids, labels = (batch["input_ids"], batch["labels"])
        n_sup = int((labels != -100).sum())
        sup = labels[0][labels[0] != -100]
        n_img = int((ids[0] == processor.image_token_id).sum())
        logger.info("  [%d] %s", k, osp.basename(str(rows[int(i)]["input"])))
        logger.info("      keys           : %s", sorted(batch.keys()))
        logger.info("      input_ids      : %s", tuple(ids.shape))
        logger.info(
            "      pixel_values   : %s  grid_thw %s",
            tuple(batch["pixel_values"].shape),
            batch["image_grid_thw"].tolist(),
        )
        logger.info(
            "      image tokens   : %d over %d frames (%d/frame)",
            n_img,
            args.max_frames,
            n_img // max(args.max_frames, 1),
        )
        logger.info(
            "      supervised     : %d of %d tokens (%.1f %%)",
            n_sup,
            ids.shape[1],
            100 * n_sup / ids.shape[1],
        )
        logger.info("      target head    : %r", tok.decode(sup[:24]))
        logger.info("      target tail    : %r", tok.decode(sup[-12:]))
        assert n_sup > 0, "no supervised tokens"
        assert n_img > 0, "no image tokens reached input_ids"
        assert (
            len(batch["image_grid_thw"]) == args.max_frames
        ), f"got {len(batch['image_grid_thw'])} frames, expected {args.max_frames} -- even sampling did not fill the frame budget"
        head = tok.decode(sup[:24]).lstrip()
        assert head.startswith(
            "<state>"
        ), f"supervised region does not start at the assistant payload: {head!r}"
        assert (
            tok.decode(sup[-12:]).rstrip().endswith(tok.eos_token)
        ), "supervised region does not end at the EOS token"
    logger.info(
        "=== SELFTEST PASSED: mask boundary, vision tokens and target text all check out. Vision budget used by the length filter: %d tokens/sample. ===",
        vision_tokens,
    )


def main():
    args = build_parser().parse_args()
    if not args.adapter_repo:
        args.adapter_repo = f"{args.hf_repo}-adapter"
    logger.info("Loading processor from %s", args.model_id)
    processor = AutoProcessor.from_pretrained(
        args.model_id, token=args.hf_token or None
    )
    ip = processor.image_processor
    vision_tokens = _vision_token_upper_bound(
        args.max_frames, args.max_image_size, ip.merge_size, ip.patch_size
    )
    rows = load_track_rows(args.data_path, args.tool_filter, args.max_samples)
    rows = filter_by_length(rows, processor.tokenizer, args.max_seq_len, vision_tokens)
    if not rows:
        raise SystemExit("Every row was filtered out by --max_seq_len.")
    if args.selftest:
        run_selftest(args, processor, rows, vision_tokens)
        return
    if not args.hf_token:
        raise SystemExit(
            "--hf_token is empty and $HF_TOKEN is unset; the run would train for hours and then fail to push. Set HF_TOKEN before training."
        )
    if not args.output_dir:
        base = os.environ.get("CKPT_BASE") or os.environ.get("TMPDIR", "/tmp")
        args.output_dir = osp.join(base, args.hf_repo.replace("/", "__"))
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info("Checkpoint dir: %s", args.output_dir)
    dataset = Dataset.from_list(rows)
    steps = max(
        1, math.ceil(len(dataset) / (args.batch_size * args.grad_accum) * args.epochs)
    )
    warmup_steps = max(1, int(round(args.warmup_ratio * steps)))
    logger.info(
        "Schedule: %d rows x %.1f epochs / (bs %d x accum %d) = %d optimizer steps, %s warmup %d, lr %.1e",
        len(dataset),
        args.epochs,
        args.batch_size,
        args.grad_accum,
        steps,
        args.lr_scheduler_type,
        warmup_steps,
        args.learning_rate,
    )
    logger.info("Loading base model (bf16, %s attention)...", args.attn_implementation)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        token=args.hf_token or None,
    )
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    model = attach_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    collator = TrackCollator(
        processor,
        args.sample_interval,
        args.max_frames,
        args.max_image_size,
        args.max_seq_len,
    )
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=True,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=warmup_steps,
        optim="adamw_torch",
        max_grad_norm=1.0,
        save_strategy="steps" if args.save_steps > 0 else "no",
        save_steps=args.save_steps if args.save_steps > 0 else 500,
        save_total_limit=2,
        push_to_hub=False,
        remove_unused_columns=False,
        label_names=["labels"],
        logging_steps=max(1, args.logging_steps),
        dataloader_num_workers=args.dataloader_num_workers,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=dataset, data_collator=collator
    )
    resume_ckpt = None
    if args.resume:
        ckpts = sorted(
            (
                c
                for c in Path(args.output_dir).glob("checkpoint-*")
                if c.is_dir() and c.name.split("-")[-1].isdigit()
            ),
            key=lambda c: int(c.name.split("-")[-1]),
        )
        resume_ckpt = str(ckpts[-1]) if ckpts else None
        logger.info("Resuming from %s", resume_ckpt or "(none found; fresh start)")
    trainer.train(resume_from_checkpoint=resume_ckpt)
    peft_model = trainer.accelerator.unwrap_model(trainer.model)
    moved = lora_movement(peft_model)
    if moved is not None and moved < 0.0001:
        logger.warning(
            "*** LoRA BARELY MOVED: ||BA*s||/||W|| = %.3e. Check learning rate and trainable parameters. ***",
            moved,
        )
    from huggingface_hub import HfApi

    api = HfApi(token=args.hf_token)
    adapter_dir = osp.join(args.output_dir, "adapter_final")
    peft_model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    _fix_adapter_card(adapter_dir, args.model_id)
    push_folder(
        api,
        adapter_dir,
        args.adapter_repo,
        args.hf_token,
        "track state-change LoRA adapter (Qwen3-VL-32B)",
    )
    if args.no_merge:
        logger.info("--no_merge: adapter pushed, skipping the merged model.")
        _report_leftovers(args.output_dir)
        return
    logger.info("Merging LoRA into the base weights...")
    try:
        del trainer.optimizer
    except AttributeError:
        pass
    torch.cuda.empty_cache()
    merged = peft_model.merge_and_unload(safe_merge=True)
    merged.config.use_cache = True
    if hasattr(merged.config, "text_config"):
        merged.config.text_config.use_cache = True
    merge_dir = osp.join(
        _pick_export_dir(
            os.environ.get("TRAIN_WORK_DIR") or "/tmp",
            90.0,
            os.environ.get("CKPT_BASE") or "/tmp",
        ),
        "merged_track",
    )
    os.makedirs(merge_dir, exist_ok=True)
    logger.info("Saving merged bf16 weights to %s", merge_dir)
    merged.save_pretrained(merge_dir, safe_serialization=True, max_shard_size="4GB")
    processor.save_pretrained(merge_dir)
    push_folder(
        api,
        merge_dir,
        args.hf_repo,
        args.hf_token,
        "track state-change SFT, LoRA merged (Qwen3-VL-32B)",
    )
    shutil.rmtree(merge_dir, ignore_errors=True)
    shutil.rmtree(adapter_dir, ignore_errors=True)
    logger.info("Done. Adapter: %s   Merged: %s", args.adapter_repo, args.hf_repo)
    _report_leftovers(args.output_dir)


if __name__ == "__main__":
    main()
