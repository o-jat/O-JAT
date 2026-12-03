from __future__ import annotations
from orchestrator_prompts import SYSTEM_PROMPT, INSTRUCTION_PROMPT
import argparse
import datetime
import hashlib
import json
import logging
import os
import os.path as osp
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from tool_space.model import ToolModel
from tool_space.track import TrackTool
from checkpoint_compat import normalize_tool_calls

try:
    from qwen_vl_utils import process_vision_info

    HAS_QWEN_VL_UTILS = True
except ImportError:
    HAS_QWEN_VL_UTILS = False
try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)
_NVME = os.environ.get("SCRATCH_BASE", "./outputs")
SEGMENT_ROOT = Path(os.environ.get("SEGMENT_ROOT", f"{_NVME}/segment"))
TRACK_ROOT = Path(os.environ.get("TRACK_ROOT", f"{_NVME}/track"))
ORCHESTRATOR_ROOT = Path(os.environ.get("ORCHESTRATOR_ROOT", f"{_NVME}/orchestrator"))
CHAT_LOG_ROOT = Path(os.environ.get("CHAT_LOG_ROOT", f"{_NVME}/chat_log"))
TOOL_CACHE_ROOT = Path(os.environ.get("TOOL_CACHE_ROOT", f"{_NVME}/tool_cache"))
MAX_VISION_FRAMES = 8
FINAL_ROUND_NOTICE = "\nTool call limit reached. No more tools can be called. Give your final answer inside <answer> and </answer> now."


@contextmanager
def suppress_output(verbose: bool):
    if verbose:
        yield
        return
    import warnings, logging as _logging

    sys.stdout.flush()
    sys.stderr.flush()
    orig_out = sys.stdout.fileno()
    orig_err = sys.stderr.fileno()
    saved_out = os.dup(orig_out)
    saved_err = os.dup(orig_err)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _logging.disable(_logging.CRITICAL)
        try:
            with open(os.devnull, "w") as fnull:
                os.dup2(fnull.fileno(), orig_out)
                os.dup2(fnull.fileno(), orig_err)
                yield
        finally:
            os.dup2(saved_out, orig_out)
            os.dup2(saved_err, orig_err)
            os.close(saved_out)
            os.close(saved_err)
            _logging.disable(_logging.NOTSET)


_DATASET_MARKERS = ("IPAD_dataset", "IPAD", "Phys-AD", "PhysAD")


def _unique_stem(seq_dir: str) -> str:
    parts = Path(seq_dir).resolve().parts
    for marker in ("IPAD_dataset", "Phys-AD", "PhysAD"):
        if marker in parts:
            idx = parts.index(marker)
            rel = parts[idx + 1 :]
            if rel:
                return "_".join(rel)
    p = Path(seq_dir).resolve()
    return f"{p.parent.name}_{p.name}"


def _nvme_rel(seq_dir: str, vqa_metadata: Dict) -> Tuple[Path, str]:
    for key in (str(seq_dir), str(Path(seq_dir).resolve())):
        entry = vqa_metadata.get(key)
        if entry:
            parts = Path(entry["video_path"]).parts
            for marker in _DATASET_MARKERS:
                if marker in parts:
                    idx = parts.index(marker)
                    rel = Path(*parts[idx:])
                    return (rel.parent, rel.name)
            p = Path(entry["video_path"])
            if p.is_absolute():
                stripped = p.parts[1:]
                p = Path(*stripped) if stripped else Path(".")
            return (p.parent, p.name)
    parts = Path(seq_dir).resolve().parts
    for marker in _DATASET_MARKERS:
        if marker in parts:
            idx = parts.index(marker)
            rel = Path(*parts[idx:])
            return (rel.parent, rel.name)
    return (Path(Path(seq_dir).parent.name), Path(seq_dir).name)


def _mask_nvme_dir(seq_dir: str, vqa_metadata: Dict) -> Path:
    parent, stem = _nvme_rel(seq_dir, vqa_metadata)
    return SEGMENT_ROOT / parent / f"{stem}_mask"


def _pred_nvme_dir(seq_dir: str, vqa_metadata: Dict) -> Path:
    parent, stem = _nvme_rel(seq_dir, vqa_metadata)
    return TRACK_ROOT / parent / stem


def _report_nvme_path(seq_dir: str, vqa_metadata: Dict) -> Path:
    parent, stem = _nvme_rel(seq_dir, vqa_metadata)
    return ORCHESTRATOR_ROOT / parent / f"{stem}_report.json"


def _vqa_eval_key(video_path: str) -> str:
    norm = str(video_path).replace("\\", "/")
    for anchor in ("Phys-AD/", "PhysAD/", "IPAD_dataset/"):
        idx = norm.find(anchor)
        if idx != -1:
            segment = norm[idx + len(anchor) :]
            break
    else:
        segment = norm.lstrip("/")
    if "." in segment.rsplit("/", 1)[-1]:
        segment = segment.rsplit(".", 1)[0]
    return segment.replace("/", "_")


def _chat_log_path(seq_dir: str, vqa_metadata: Dict) -> Path:
    parent, stem = _nvme_rel(seq_dir, vqa_metadata)
    return CHAT_LOG_ROOT / parent / f"{stem}.json"


def _tool_cache_path(seq_dir: str, vqa_metadata: Dict) -> Path:
    parent, stem = _nvme_rel(seq_dir, vqa_metadata)
    return TOOL_CACHE_ROOT / parent / f"{stem}.json"


TOOL_CACHE_VERSION = 1
TOOL_CACHE_MODES = ("rw", "read", "write", "off")


class ToolCache:

    def __init__(self, path: Path, mode: str = "rw", tool_model: str = ""):
        self.path = Path(path)
        self.mode = mode if mode in TOOL_CACHE_MODES else "off"
        self.tool_model = tool_model
        self._data: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()

    @property
    def readable(self) -> bool:
        return self.mode in ("rw", "read")

    @property
    def writable(self) -> bool:
        return self.mode in ("rw", "write")

    @staticmethod
    def make_key(tool: str, args: Dict[str, Any]) -> str:
        canon = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)
        return f"{tool}|{hashlib.sha1(canon.encode('utf-8')).hexdigest()[:16]}"

    def _load(self) -> Dict[str, Any]:
        if self._data is not None:
            return self._data
        data = None
        try:
            if self.path.is_file():
                data = json.loads(self.path.read_text())
                if data.get("version") != TOOL_CACHE_VERSION:
                    logger.warning(
                        "[tool_cache] %s has version %s (expected %s); ignoring it.",
                        self.path,
                        data.get("version"),
                        TOOL_CACHE_VERSION,
                    )
                    data = None
        except Exception as e:
            logger.warning(
                "[tool_cache] unreadable manifest %s (%s); ignoring it.", self.path, e
            )
            data = None
        if data is None or not isinstance(data.get("entries"), dict):
            data = {"version": TOOL_CACHE_VERSION, "entries": {}}
        self._data = data
        return data

    def get(self, tool: str, args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.readable:
            return None
        entry = self._load()["entries"].get(self.make_key(tool, args))
        return entry if entry and entry.get("tool_model") == self.tool_model else None

    def put(
        self, tool: str, args: Dict[str, Any], result: str, state: Dict[str, Any]
    ) -> None:
        if not self.writable:
            return
        with self._lock:
            data = self._load()
            data["entries"][self.make_key(tool, args)] = {
                "tool": tool,
                "args": args,
                "result": result,
                "state": state,
                "tool_model": self.tool_model,
                "written": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            self._flush(data)

    def _flush(self, data: Dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(
                f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp.write_text(json.dumps(data, indent=1))
            os.replace(tmp, self.path)
        except Exception as e:
            logger.warning("[tool_cache] could not write %s: %s", self.path, e)


def _load_frames_from_dir(
    frames_dir: str, sample_interval: int = 1, max_frames: int = MAX_VISION_FRAMES
) -> List[Tuple[int, np.ndarray]]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_files = sorted(
        (p for p in Path(frames_dir).iterdir() if p.suffix.lower() in exts)
    )
    if not all_files:
        return []
    sampled = [f for (i, f) in enumerate(all_files) if i % sample_interval == 0]
    if len(sampled) > max_frames:
        step = (len(sampled) - 1) / (max_frames - 1)
        sampled = [sampled[round(i * step)] for i in range(max_frames)]
    frames = []
    for f in sampled:
        if HAS_CV2:
            img = cv2.imread(str(f))
            if img is not None:
                frames.append(
                    (all_files.index(f), cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                )
        else:
            img = np.array(Image.open(f).convert("RGB"))
            frames.append((all_files.index(f), img))
    return frames


class ModelRegistry:

    def __init__(self):
        self.orchestrator_model: Optional[Any] = None
        self.orchestrator_processor: Optional[Any] = None
        self.tool_model: Optional[Any] = None
        self.tool_processor: Optional[Any] = None
        self.sam3_segmenter: Optional[Any] = None
        self._segment_mod: Optional[Any] = None
        self.track_specialist: Optional[Any] = None
        self.orchestrator_lock = threading.Lock()
        self.tool_lock = threading.Lock()
        self.sam3_lock = threading.Lock()

    def load_orchestrator(self, model_id, hf_token=None):
        self.orchestrator_model_id = model_id
        kwargs = {"token": hf_token} if hf_token else {}
        self.orchestrator_processor = AutoProcessor.from_pretrained(model_id, **kwargs)
        self.orchestrator_model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto", **kwargs
        )
        self.orchestrator_model.eval()

    def load_tool_model(self, model_id, hf_token=None):
        self.tool_model, self.tool_processor = ToolModel.get_model_and_processor()

    def load_track_specialist(
        self,
        adapter_id: str,
        hf_token: Optional[str] = None,
        max_frames: int = 8,
        max_image_size: int = 512,
    ):
        spec = TrackTool(
            adapter_id,
            hf_token=hf_token,
            max_frames=max_frames,
            max_image_size=max_image_size,
        )
        spec.load()
        self.track_specialist = spec
        self.track_adapter_id = adapter_id

    def load_segment_tool(self, verbose=False):
        from tool_space import segment

        self._segment_mod = segment
        with suppress_output(verbose):
            self.sam3_segmenter = segment.SAM3Segmenter()
            self.sam3_segmenter._ensure_loaded()


def _load_frames_evenly(
    frames_dir: str, max_frames: int, max_image_size: int
) -> List[Image.Image]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted((p for p in Path(frames_dir).iterdir() if p.suffix.lower() in exts))
    if not files:
        return []
    if len(files) <= max_frames:
        want = list(range(len(files)))
    else:
        step = (len(files) - 1) / (max_frames - 1) if max_frames > 1 else 0
        want = [round(i * step) for i in range(max_frames)]
    out = []
    for i in want:
        img = Image.open(files[i]).convert("RGB")
        if max_image_size and max_image_size > 0:
            img.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
        out.append(img)
    return out


def _summarise_state_changes(
    state_changes: List[dict], identified_events: List[Any]
) -> str:
    return f"State Changes:\n{json.dumps(state_changes, ensure_ascii=False)}\nIdentified Events:\n{json.dumps(identified_events, ensure_ascii=False)}"


_REGISTRY: Optional[ModelRegistry] = None


class ToolSpace:

    def __init__(
        self,
        base_dir: str,
        verbose: bool = False,
        vlm_model: str = "qwen",
        tool_cache_mode: str = "rw",
        tool_model_id: str = "",
    ):
        self.base_dir = Path(base_dir)
        self.verbose = verbose
        self.vlm_model = vlm_model
        self.tool_cache_mode = tool_cache_mode
        self.tool_model_id = tool_model_id
        self.cache: Optional[ToolCache] = None

        self.project_root = self.base_dir
        self.seq_dir: str = ""
        self.local_frames_dir: str = ""
        self.stem: str = ""
        self.mask_path: str = ""
        self.mask_frame_id: int = 0
        self.detected_objects: List[str] = []
        self.narrate: str = ""
        self.dynamic_fps: Optional[int] = None
        self.pred_name: str = ""
        self.src_pred_path: str = ""
        self.jpeg_images_dir: str = ""
        self.pred_out_dir: str = ""

    @property
    def _reg(self) -> ModelRegistry:
        assert _REGISTRY is not None, "ModelRegistry not initialised."
        return _REGISTRY

    @property
    def _segment_mod(self):
        return self._reg._segment_mod

    def prepare_sample(self, seq_dir: str):
        self.seq_dir = seq_dir
        self.stem = _unique_stem(seq_dir)
        self.cache = ToolCache(
            _tool_cache_path(seq_dir, {}),
            mode=self.tool_cache_mode,
            tool_model=self.tool_model_id,
        )
        self.mask_path = ""
        self.mask_frame_id = 0
        self.detected_objects = []
        self.narrate = ""
        self.dynamic_fps = None
        self.pred_name = ""
        self.src_pred_path = ""
        self.jpeg_images_dir = ""
        self.pred_out_dir = ""
        tid = threading.get_ident()
        tmp_label = f"stvad_{self.stem}_{os.getpid()}_{tid}"
        tmp_parent = Path(tempfile.mkdtemp(prefix=tmp_label + "_"))
        local_dir = tmp_parent / self.stem
        local_dir.mkdir(parents=True, exist_ok=True)
        exts = {".jpg", ".jpeg", ".png"}
        frame_files = sorted(
            (f for f in Path(seq_dir).iterdir() if f.suffix.lower() in exts)
        )
        for new_idx, src in enumerate(frame_files):
            dst = local_dir / f"{new_idx:07d}{src.suffix}"
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        self.local_frames_dir = str(local_dir)
        if self.verbose:
            logger.info(
                f"[prepare_sample] Linked {len(frame_files)} frames → {local_dir}"
            )

    def _cache_get(self, tool: str, args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.cache is None:
            return None
        return self.cache.get(tool, args)

    def _cache_put(
        self, tool: str, args: Dict[str, Any], result: str, state: Dict[str, Any]
    ) -> None:
        if self.cache is None:
            return
        self.cache.put(tool, args, result, state)

    def tool_segment(self, num_scan_frames: int = 5) -> str:
        if not self.local_frames_dir:
            return json.dumps({"error": "prepare_sample() not called."})
        cache_args = {"num_scan_frames": int(num_scan_frames)}
        hit = self._cache_get("segment", cache_args)
        if hit is not None:
            st = hit.get("state") or {}
            mp = st.get("mask_path", "")
            if (
                st.get("objects")
                and st.get("mask_frame_id") is not None
                and osp.isfile(mp)
            ):
                self.detected_objects = list(st["objects"])
                self.mask_frame_id = int(st["mask_frame_id"])
                self.mask_path = mp
                logger.info(
                    "  [segment] cache HIT (%d objects, mask_frame_id=%d)",
                    len(self.detected_objects),
                    self.mask_frame_id,
                )
                return hit["result"]
            logger.info(
                "  [segment] cache entry incomplete or mask missing -> recomputing."
            )
        try:
            mod = self._segment_mod
            if mod is None:
                return json.dumps({"error": "segment module not loaded."})
            input_proc = mod.InputProcessor(self.local_frames_dir, None, frame_index=0)
            first_frame_path, _ = input_proc.process()
            detector = mod.VLMObjectDetector(self.vlm_model)
            if hasattr(detector, "set_model") and self._reg.tool_model is not None:
                detector.set_model(self._reg.tool_model, self._reg.tool_processor)
            with self._reg.tool_lock:
                objects = detector.detect_objects(first_frame_path)
            if not objects:
                return json.dumps([])
            self.detected_objects = objects
            segmenter = self._reg.sam3_segmenter
            with self._reg.sam3_lock:
                best_frame_idx, mask, _ = mod.scan_frames_for_objects(
                    input_proc,
                    objects,
                    segmenter,
                    num_frames_to_scan=num_scan_frames,
                    threshold=0.1,
                )
            self.mask_frame_id = best_frame_idx
            if not np.any(mask > 0):
                if self.verbose:
                    logger.warning("[segment] SAM3 returned empty mask.")
                return json.dumps(objects)
            nvme_mask_dir = _mask_nvme_dir(self.seq_dir, {})
            nvme_mask_dir.mkdir(parents=True, exist_ok=True)
            mask_path = nvme_mask_dir / "0000000.png"
            mod.save_vos_mask(mask, str(mask_path))
            vis = nvme_mask_dir / "0000000_vis.png"
            if vis.exists():
                vis.unlink(missing_ok=True)
            obj_path = nvme_mask_dir / "obj.json"
            with open(obj_path, "w") as f:
                json.dump(objects, f, indent=2)
            self.mask_path = str(mask_path)
            if self.verbose:
                logger.info(f"[segment] Objects: {objects}")
            result = json.dumps(objects)
            self._cache_put(
                "segment",
                cache_args,
                result,
                {
                    "objects": objects,
                    "mask_frame_id": int(self.mask_frame_id),
                    "mask_path": str(mask_path),
                },
            )
            return result
        except Exception as e:
            if self.verbose:
                traceback.print_exc()
            return json.dumps({"error": str(e)})

    def tool_narrate(self, objects: List[str]) -> str:
        if not objects:
            objects = self.detected_objects or ["the objects in the scene"]
        cache_args = {"objects": list(objects)}
        hit = self._cache_get("narrate", cache_args)
        if hit is not None:
            st = hit.get("state") or {}
            self.narrate = st.get("narrate", hit["result"])
            self.dynamic_fps = st.get("dynamic_fps")
            logger.info("  [narrate] cache HIT (fps=%s)", self.dynamic_fps)
            return hit["result"]
        from tool_space.narrate import generate_narration_and_fps

        gen_kwargs: Dict[str, Any] = dict(
            frames_dir=self.local_frames_dir,
            objects=objects,
            vlm_model=self.vlm_model,
            verbose=self.verbose,
        )
        if self._reg.tool_model is not None:
            gen_kwargs["vlm_model"] = "qwen"
        with self._reg.tool_lock:
            narrate, dynamic_fps = generate_narration_and_fps(**gen_kwargs)
        self.narrate = narrate
        self.dynamic_fps = dynamic_fps
        if self.verbose:
            logger.info(f"[narrate] FPS={dynamic_fps}  narrate[:100]='{narrate[:100]}'")
        result = narrate if narrate else "No narrate generated."
        if narrate:
            self._cache_put(
                "narrate",
                cache_args,
                result,
                {"narrate": narrate, "dynamic_fps": dynamic_fps},
            )
        return result

    def _track_via_specialist(self, spec, cache_args: Dict[str, Any]) -> str:
        frames = _load_frames_evenly(
            self.local_frames_dir, spec.max_frames, spec.max_image_size
        )
        if not frames:
            logger.error(
                "[track] no frames under %s; this video reaches orchestrator with an EMPTY state-change list.",
                self.local_frames_dir,
            )
            return "Error: no frames available for state-change extraction."
        objects = list(self.detected_objects or [])
        if not objects:
            logger.error(
                "[track] segment produced 0 objects for %s; refusing to run the track specialist on an empty object list.",
                self.pred_name or self.stem,
            )
            return "Error: no segment objects; run segment first."
        t0 = time.time()
        with self._reg.tool_lock:
            parsed, raw = spec.generate_state_changes(frames, objects)
        dt = time.time() - t0
        if parsed is None:
            logger.error(
                "[track] track specialist produced no parseable <state> JSON for %s after %.1f min. This video will reach orchestrator with an EMPTY state-change list. Raw head: %r",
                self.pred_name or self.stem,
                dt / 60.0,
                raw[:300],
            )
            return "Error: track specialist returned no parseable state JSON."
        state_changes = parsed.get("state_changes")
        state_changes = state_changes if isinstance(state_changes, list) else []
        events = parsed.get("identified_events")
        events = events if isinstance(events, list) else []
        try:
            dst = _pred_nvme_dir(self.seq_dir, {})
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "track_specialist.json").write_text(
                json.dumps(
                    {
                        "adapter": spec.adapter_id,
                        "objects": objects,
                        "num_frames": len(frames),
                        "state_changes": state_changes,
                        "identified_events": events,
                        "raw": raw,
                    },
                    ensure_ascii=False,
                    indent=1,
                )
            )
        except OSError as e:
            logger.warning("[track] could not persist specialist output: %s", e)
        summary = _summarise_state_changes(state_changes, events)
        if self.verbose:
            sev = {}
            for c in state_changes:
                if isinstance(c, dict):
                    sev[c.get("severity", "?")] = sev.get(c.get("severity", "?"), 0) + 1
            logger.info(
                "[track] specialist  frames=%d  objects=%d  state_changes=%d  events=%d  severity=%s  %.1f min",
                len(frames),
                len(objects),
                len(state_changes),
                len(events),
                sev,
                dt / 60.0,
            )
        self._cache_put(
            "track",
            cache_args,
            summary,
            {
                "pred_name": self.pred_name or self.stem,
                "track_adapter": spec.adapter_id,
                "num_objects": len(objects),
                "num_state_changes": len(state_changes),
                "num_events": len(events),
            },
        )
        return summary

    def tool_track(self, fps=3):
        if not self.local_frames_dir:
            return "Error: prepare_sample() not called."
        if not self.detected_objects:
            return "Error: run segment first to identify objects."
        specialist = self._reg.track_specialist
        if specialist is None:
            raise RuntimeError("track specialist has not been loaded")
        self.pred_name = Path(self.local_frames_dir).name
        cache_args = dict(
            track=specialist.adapter_id,
            frames=specialist.max_frames,
            image_size=specialist.max_image_size,
            objects=self.detected_objects,
        )
        hit = self._cache_get("track", cache_args)
        if hit is not None:
            return hit["result"]
        return self._track_via_specialist(specialist, cache_args)

    def cleanup_sample(self):
        if self.local_frames_dir:
            shutil.rmtree(Path(self.local_frames_dir).parent, ignore_errors=True)
            self.local_frames_dir = ""


class AgenticSystem:

    def __init__(
        self,
        base_dir: str,
        max_image_size: int = 512,
        sample_interval: int = 10,
        vlm_model_tag: str = "qwen",
        verbose: bool = False,
        tool_cache_mode: str = "rw",
        tool_model_id: str = "",
    ):
        self.base_dir = base_dir
        self.max_image_size = max_image_size
        self.sample_interval = sample_interval
        self.verbose = verbose
        self.vlm_model_tag = vlm_model_tag
        self.tool_cache_mode = tool_cache_mode
        self.tool_model_id = tool_model_id

    def _build_vision_content(self, frames_dir: str) -> List[Dict]:
        frames = _load_frames_from_dir(
            frames_dir,
            sample_interval=self.sample_interval,
            max_frames=MAX_VISION_FRAMES,
        )
        content = []
        for _, arr in frames:
            img = Image.fromarray(arr)
            img.thumbnail(
                (self.max_image_size, self.max_image_size), Image.Resampling.LANCZOS
            )
            content.append({"type": "image", "image": img})
        return content

    def _generate(self, messages: List[Dict]) -> str:
        reg = _REGISTRY
        model = reg.orchestrator_model
        processor = reg.orchestrator_processor
        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if HAS_QWEN_VL_UTILS:
            image_inputs, video_inputs = process_vision_info(messages)
        else:
            image_inputs = []
            for msg in messages:
                for blk in msg.get("content", []):
                    if blk.get("type") == "image":
                        image_inputs.append(blk["image"])
            video_inputs = None
        inputs = processor(
            text=[text_prompt],
            images=image_inputs if image_inputs else None,
            videos=video_inputs if video_inputs else None,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        with reg.orchestrator_lock:
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=4096,
                    pad_token_id=processor.tokenizer.pad_token_id,
                    eos_token_id=processor.tokenizer.eos_token_id,
                )
        trimmed = [
            out[len(inp) :] for (inp, out) in zip(inputs.input_ids, generated_ids)
        ]
        return processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

    @staticmethod
    def _dispatch_tool(
        tool_backend: "ToolSpace", tool_name: str, arguments: Dict
    ) -> str:
        if tool_name == "segment":
            return tool_backend.tool_segment(
                num_scan_frames=int(arguments.get("num_scan_frames", 5))
            )
        elif tool_name == "narrate":
            objects = arguments.get("objects", [])
            if isinstance(objects, str):
                try:
                    objects = json.loads(objects)
                except json.JSONDecodeError:
                    objects = [objects]
            return tool_backend.tool_narrate(objects=objects)
        elif tool_name == "track":
            return tool_backend.tool_track(fps=int(arguments.get("fps", 3)))
        else:
            return f"Error: unknown tool '{tool_name}'."

    @staticmethod
    def _serialize_messages(messages: List[Dict]) -> List[Dict]:
        import copy

        serializable: List[Dict] = []
        for msg in messages:
            new_msg = {"role": msg["role"], "content": []}
            for blk in msg.get("content", []):
                if not isinstance(blk, dict):
                    new_msg["content"].append(str(blk))
                    continue
                if blk.get("type") == "image":
                    img_obj = blk.get("image", None)
                    size_str = ""
                    try:
                        size_str = (
                            f" size={img_obj.size}" if img_obj is not None else ""
                        )
                    except Exception:
                        pass
                    new_msg["content"].append(
                        {"type": "image", "image": f"<PIL.Image{size_str}>"}
                    )
                else:
                    new_msg["content"].append(copy.deepcopy(blk))
            serializable.append(new_msg)
        return serializable

    def infer_sample(self, seq_dir: str, vqa_entry: Dict, max_turns: int = 5) -> Dict:
        tool_backend = ToolSpace(
            base_dir=self.base_dir,
            verbose=self.verbose,
            vlm_model=self.vlm_model_tag,
            tool_cache_mode=self.tool_cache_mode,
            tool_model_id=self.tool_model_id,
        )
        tool_backend.prepare_sample(seq_dir)
        try:
            local_frames_dir = tool_backend.local_frames_dir
            messages: List[Dict] = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}
            ]
            vision_blocks = self._build_vision_content(local_frames_dir)
            user_content = vision_blocks + [
                {"type": "text", "text": INSTRUCTION_PROMPT}
            ]
            messages.append({"role": "user", "content": user_content})
            if self.verbose:
                logger.info(
                    f"[infer_sample] Agentic loop for '{Path(seq_dir).name}' ({len(vision_blocks)} vision frames)"
                )
            final_answer: Optional[Dict] = None
            turn_count = 0
            while turn_count < max_turns:
                turn_count += 1
                if self.verbose:
                    logger.info(
                        f"  --- Turn {turn_count}/{max_turns} [{Path(seq_dir).name}] ---"
                    )
                response_text = normalize_tool_calls(self._generate(messages))
                if self.verbose:
                    preview = response_text[:300].replace("\n", " ")
                    logger.info(
                        f"  [VLM] {preview}{('…' if len(response_text) > 300 else '')}"
                    )
                messages.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": response_text.strip()}],
                    }
                )
                tool_match = re.search(
                    "<tool>\\s*(.*?)\\s*</tool>", response_text, re.DOTALL
                )
                if tool_match and turn_count >= max_turns:
                    logger.warning(
                        "  [loop] tool call on the final round of %s ignored.",
                        Path(seq_dir).name,
                    )
                    tool_match = None
                if tool_match:
                    raw_json = tool_match.group(1).strip()
                    try:
                        tool_data = json.loads(raw_json)
                        if not isinstance(tool_data, dict) or not isinstance(
                            tool_data.get("arguments", {}), dict
                        ):
                            raise ValueError(
                                "Tool call and arguments must be JSON objects"
                            )
                        tool_name = tool_data.get("name", "")
                        tool_args = tool_data.get("arguments", {})
                    except (json.JSONDecodeError, ValueError):
                        info_result = "Error: could not parse tool call JSON."
                    else:
                        if self.verbose:
                            logger.info(f"  [Tool] '{tool_name}' args={tool_args}")
                        try:
                            info_result = self._dispatch_tool(
                                tool_backend, tool_name, tool_args
                            )
                        except (TypeError, ValueError) as exc:
                            info_result = f"Error: invalid tool arguments: {exc}"
                        if self.verbose:
                            preview = str(info_result)[:200].replace("\n", " ")
                            logger.info(
                                f"  [Tool result] {preview}{('…' if len(str(info_result)) > 200 else '')}"
                            )
                    info_text = f"<information>{info_result}</information>"
                    if turn_count + 1 == max_turns:
                        info_text += FINAL_ROUND_NOTICE
                    messages.append(
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": info_text}],
                        }
                    )
                    continue
                answer_match = re.search(
                    "<answer>\\s*(.*?)\\s*</answer>", response_text, re.DOTALL
                )
                if answer_match:
                    raw_answer = answer_match.group(1).strip()
                    raw_answer = re.sub("^```(?:json)?\\s*", "", raw_answer)
                    raw_answer = re.sub("\\s*```$", "", raw_answer)
                    try:
                        final_answer = json.loads(raw_answer)
                    except json.JSONDecodeError:
                        final_answer = None
                    break
                if self.verbose:
                    logger.warning("  [loop] No <tool> or <answer> found. Stopping.")
                break
            converged = (
                isinstance(final_answer, dict)
                and isinstance(final_answer.get("anomalies"), list)
                and all((isinstance(a, dict) for a in final_answer["anomalies"]))
            )
            if not converged:
                final_answer = {
                    "reasoning_trace": "Max turns reached without explicit answer.",
                    "anomalies": [],
                    "overall_confidence": 0.0,
                    "summary": "Inference did not converge within the turn limit.",
                }
            report_path = _report_nvme_path(seq_dir, vqa_entry)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            anomalies = final_answer.get("anomalies") or []
            if not isinstance(anomalies, list):
                anomalies = []
            raw_conf = final_answer.get("overall_confidence")
            try:
                overall_confidence = float(raw_conf)
                if not overall_confidence == overall_confidence:
                    raise ValueError("NaN")
                overall_confidence = max(0.0, min(1.0, overall_confidence))
                confidence_imputed = False
            except (TypeError, ValueError):
                overall_confidence = 0.0
                confidence_imputed = True
                logger.warning(
                    "[report] %s: overall_confidence missing/invalid (%r); defaulting to 0.0 (neutral score 0.5).",
                    Path(seq_dir).name,
                    raw_conf,
                )
            for a in anomalies:
                if not isinstance(a, dict):
                    continue
                try:
                    a["confidence"] = max(0.0, min(1.0, float(a.get("confidence"))))
                except (TypeError, ValueError):
                    a["confidence"] = overall_confidence
            full_report = {
                "video_name": _vqa_eval_key(
                    vqa_entry.get("orig_video_path")
                    or vqa_entry.get("video_path")
                    or seq_dir
                ),
                "prediction_name": tool_backend.pred_name,
                "anomaly_detected": bool(anomalies),
                "num_anomalies": len(anomalies),
                "overall_severity": (
                    anomalies[-1].get("severity", "none") if anomalies else "none"
                ),
                **final_answer,
                "anomaly_detected": bool(anomalies),
                "num_anomalies": len(anomalies),
                "anomalies": anomalies,
                "overall_confidence": overall_confidence,
                "confidence_imputed": confidence_imputed,
                "turns_used": turn_count,
                "orig_video_path": vqa_entry.get("orig_video_path", ""),
                "orchestrator_model_id": getattr(
                    _REGISTRY, "orchestrator_model_id", ""
                ),
                "tool_model_id": ToolModel._model_id,
                "track_adapter": getattr(_REGISTRY, "track_adapter_id", ""),
                "max_turns": max_turns,
                "converged": converged,
            }
            with open(report_path, "w") as fh:
                json.dump(full_report, fh, indent=4)
            chat_log_path = _chat_log_path(seq_dir, vqa_entry)
            chat_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(chat_log_path, "w") as fh:
                json.dump(self._serialize_messages(messages), fh, indent=4)
            if self.verbose:
                logger.info(f"  [output] Report  → {report_path}")
                logger.info(f"  [output] ChatLog → {chat_log_path}")
        finally:
            tool_backend.cleanup_sample()
        return {
            "success": True,
            "seq_dir": seq_dir,
            "report_path": str(report_path),
            "anomaly_detected": full_report["anomaly_detected"],
            "turns_used": turn_count,
            "final_answer": final_answer,
        }


def _worker(
    pipeline: "AgenticSystem",
    seq_dir: Path,
    vqa_metadata: Dict,
    max_turns: int,
    verbose: bool,
) -> Dict:
    vp = seq_dir
    sample_entry = (
        vqa_metadata.get(str(vp))
        or vqa_metadata.get(str(vp.resolve()))
        or {"video_path": str(vp)}
    )
    try:
        result = pipeline.infer_sample(
            seq_dir=str(vp), vqa_entry=sample_entry, max_turns=max_turns
        )
        return result
    except Exception as e:
        if verbose:
            traceback.print_exc()
        return {"success": False, "seq_dir": str(vp), "error": str(e)}


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Object-centric tool-use anomaly detection.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--vqa_data", required=True)
    p.add_argument(
        "--orchestrator_model_id", default="QiLong26/Qwen3-VL-8B-VQA-SFT-RL-v3"
    )
    p.add_argument("--hf_token", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--sample_interval", type=int, default=10)
    p.add_argument("--max_image_size", type=int, default=512)
    p.add_argument("--max_turns", type=int, default=5)
    p.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of parallel inference threads (default: 1).",
    )
    p.add_argument(
        "--shard",
        default=None,
        metavar="I/N",
        help="Process only shard I of N (0-based), e.g.",
    )
    p.add_argument("--output_file", default="inference_results.jsonl")
    p.add_argument("--base_dir", default=None)
    p.add_argument("--vlm_tool_model", default="qwen", choices=["qwen"])
    p.add_argument("--subset", default=None)
    p.add_argument(
        "--tool_cache",
        choices=list(TOOL_CACHE_MODES),
        default="rw",
        help="Reuse segment/narrate/track outputs across checkpoints (they depend on the tool VLM and the tracker, never on the orchestrator being scored).",
    )
    p.add_argument(
        "--tool_cache_dir",
        default=None,
        help=f"Override TOOL_CACHE_ROOT (default {TOOL_CACHE_ROOT}). Keep it SHARED between checkpoints -- unlike the report root, which must be fresh per checkpoint.",
    )
    p.add_argument(
        "--track_adapter",
        default="QiLong26/Qwen3-VL-32B-stage2-SFT-adapter",
        help="Hub id or local path of the trained track LoRA adapter (e.g.",
    )
    p.add_argument(
        "--track_max_frames",
        type=int,
        default=8,
        help="Frames the specialist sees, evenly spaced over the clip.",
    )
    p.add_argument(
        "--track_max_image_size",
        type=int,
        default=512,
        help="Must match tool_enhance.py --max_image_size (512).",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main():
    global _REGISTRY, TOOL_CACHE_ROOT
    args = get_parser().parse_args()
    base_dir = args.base_dir or osp.dirname(osp.abspath(__file__))
    tool_model_id = ToolModel._model_id
    if args.tool_cache_dir:
        TOOL_CACHE_ROOT = Path(args.tool_cache_dir)
    roots = [SEGMENT_ROOT, TRACK_ROOT, ORCHESTRATOR_ROOT, CHAT_LOG_ROOT]
    if args.tool_cache != "off":
        roots.append(TOOL_CACHE_ROOT)
        logger.info(f"Tool cache: mode={args.tool_cache}  root={TOOL_CACHE_ROOT}")
    else:
        logger.info("Tool cache: disabled (--tool_cache off).")
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)
    _REGISTRY = ModelRegistry()

    _REGISTRY.load_orchestrator(args.orchestrator_model_id, hf_token=args.hf_token)
    _REGISTRY.load_tool_model(tool_model_id, hf_token=args.hf_token)
    _REGISTRY.load_segment_tool(verbose=args.verbose)
    if args.track_adapter:
        _REGISTRY.load_track_specialist(
            args.track_adapter,
            hf_token=args.hf_token,
            max_frames=args.track_max_frames,
            max_image_size=args.track_max_image_size,
        )
        logger.info(
            "track specialist %s (%d frames @ %d px).",
            args.track_adapter,
            args.track_max_frames,
            args.track_max_image_size,
        )
    else:
        raise ValueError("--track_adapter must name an adapter or base")
    logger.info(f"Reading VQA file: {args.vqa_data}")
    vqa_metadata: Dict[str, Dict] = {}
    try:
        with open(args.vqa_data, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                vp = data.get("video_path", "")
                if not vp:
                    continue
                vqa_metadata[vp] = data
                vqa_metadata[str(Path(vp).resolve())] = data
    except Exception as e:
        logger.error(f"Error reading VQA file: {e}")
        sys.exit(1)
    logger.info(f"Loaded {len(vqa_metadata) // 2} VQA entries.")
    seen_dirs: set = set()
    seq_dirs: List[Path] = []
    for vp_str, entry in vqa_metadata.items():
        if entry.get("split") != args.split:
            continue
        vp = Path(vp_str).resolve()
        if str(vp) in seen_dirs:
            continue
        if not vp.is_dir():
            continue
        has_images = (
            any(vp.glob("*.jpg")) or any(vp.glob("*.jpeg")) or any(vp.glob("*.png"))
        )
        if not has_images:
            continue
        seq_dirs.append(vp)
        seen_dirs.add(str(vp))
    seq_dirs.sort()
    if not seq_dirs:
        logger.error(
            f"No sequences found in '{args.vqa_data}' matching split='{args.split}'."
        )
        sys.exit(0)
    logger.info(f"Found {len(seq_dirs)} sequence(s) with split='{args.split}'.")
    if args.shard:
        try:
            shard_i_s, shard_n_s = str(args.shard).split("/")
            shard_i, shard_n = (int(shard_i_s), int(shard_n_s))
        except ValueError:
            logger.error(f"--shard must look like 'I/N'; got '{args.shard}'.")
            sys.exit(2)
        if shard_n < 1 or not 0 <= shard_i < shard_n:
            logger.error(
                f"--shard '{args.shard}' out of range (need 0 <= I < N, N >= 1)."
            )
            sys.exit(2)
        total_seqs = len(seq_dirs)
        seq_dirs = seq_dirs[shard_i::shard_n]
        logger.info(
            f"Shard {shard_i}/{shard_n}: {len(seq_dirs)} of {total_seqs} sequence(s)."
        )
    pipeline = AgenticSystem(
        base_dir=base_dir,
        max_image_size=args.max_image_size,
        sample_interval=args.sample_interval,
        vlm_model_tag=args.vlm_tool_model,
        verbose=args.verbose,
        tool_cache_mode=args.tool_cache,
        tool_model_id=tool_model_id,
    )
    pending: List[Path] = []
    for vp in seq_dirs:
        rpt = _report_nvme_path(str(vp), vqa_metadata)
        if rpt.is_file():
            if args.verbose:
                logger.info(f"[SKIP] {rpt.name} already exists.")
            continue
        if args.subset and args.subset not in str(vp):
            continue
        pending.append(vp)
    logger.info(
        f"{len(pending)} sequence(s) to process  ({len(seq_dirs) - len(pending)} already done)."
    )
    if not pending:
        logger.info("Nothing to do.")
        return
    failed: List[Path] = []
    succeeded: int = 0
    num_workers = min(args.num_workers, len(pending))
    logger.info(f"Launching {num_workers} worker thread(s).")
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_vp = {
            executor.submit(
                _worker, pipeline, vp, vqa_metadata, args.max_turns, args.verbose
            ): vp
            for vp in pending
        }
        progress = tqdm(
            as_completed(future_to_vp),
            total=len(pending),
            desc="Inference",
            dynamic_ncols=True,
        )
        for future in progress:
            vp = future_to_vp[future]
            result = future.result()
            if result.get("success"):
                succeeded += 1
                if args.verbose:
                    logger.info(
                        f"  [OK] {Path(result['seq_dir']).name}  turns={result['turns_used']}  anomaly={result['anomaly_detected']}"
                    )
            else:
                failed.append(vp)
                logger.error(
                    f"  [ERROR] {Path(result['seq_dir']).name}: {result.get('error', 'unknown')}"
                )
    total = len(pending)
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Done.  {succeeded}/{total} succeeded.")
    if failed:
        logger.warning(f"{len(failed)} failure(s):")
        for ff in failed:
            logger.warning(f"  {ff}")
        sys.exit(1)


if __name__ == "__main__":
    main()
