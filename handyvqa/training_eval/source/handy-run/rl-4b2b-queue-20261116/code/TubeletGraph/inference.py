#!/usr/bin/env python3
"""
Agentic Tool-Use Inference Pipeline for the IPAD Dataset.

Architecture
------------
Each sample is processed through an agentic loop (max 5 turns):
  1. The VLM receives only the raw video frames + the anomaly-detection question.
  2. The VLM may call tools via <tool>…</tool> blocks:
       - segment  → segment object grounding (vlm_mask_grounded_org.py + SAM3)
       - narrate → generate_narrate_and_fps()
       - track  → track TubeletGraph (quick_run.py)
  3. Each tool result is appended to the conversation as
       {"role": "user", "content": [{"type":"text","text":"<information>…</information>"}]}
     so the next turn sees the full accumulated context.
  4. When the VLM emits <answer>…</answer> (or the turn limit is hit)
     the JSON payload is parsed and written to NVMe orchestrator.
  5. Local scratch (tmp frames, _custom_dataset, _pred_out) is cleaned
     after every sample, successful or not.

GPU Layout:
  Both VLMs and SAM3 use device_map="auto" so HuggingFace/Accelerate
  distributes weights across all visible GPUs automatically.

Parallelism:
  Samples are processed in parallel using a thread pool.  All CUDA models are
  shared read-only across threads; the GIL is released during torch.no_grad()
  forward passes so threads make genuine parallel progress.
  A threading.Lock guards each model's forward pass to prevent concurrent
  use of the same model weights from multiple threads.

NVMe layout (mirrors pipe_IPAD.py conventions):
  segment  →  /work/nvme/bgiv/qilong/segment/IPAD/…/<stem>_mask/
  track  →  /work/nvme/bgiv/qilong/track/IPAD/…/<stem>/
  orchestrator  →  /work/nvme/bgiv/qilong/orchestrator/IPAD/…/<stem>_report.json
  Messages →  /work/nvme/bgiv/qilong/chat_log/IPAD/…/<stem>.json

Usage:
    python infer_agentic_IPAD.py \\
        --vqa_data  /path/to/IPAD_VQA.jsonl \\
        --config    configs/default.yaml \\
        --model_id  Qwen/Qwen3-VL-7B-Instruct \\
        --split     test \\
        --sample_interval 10 \\
        --max_image_size  512 \\
        --output_file inference_results.jsonl \\
        --num_workers 4 \\
        [--verbose]
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import logging
import os
import os.path as osp
import re
import shutil
import subprocess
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
from tqdm import trange, tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from qwen_manager import QwenSingleton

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

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# NVMe storage roots  — keep in sync with pipe_IPAD.py
# ---------------------------------------------------------------------------
SEGMENT_ROOT   = Path("/work/nvme/bgiv/qilong/segment")
TRACK_ROOT   = Path("/work/nvme/bgiv/qilong/track")
ORCHESTRATOR_ROOT   = Path("/work/nvme/bgiv/qilong/orchestrator")
CHAT_LOG_ROOT = Path("/work/nvme/bgiv/qilong/chat_log")

# Maximum frames sent to VLM for the initial video question
MAX_VISION_FRAMES = 8

# ---------------------------------------------------------------------------
# System / instruction prompts  (mirror the example in the JSONL)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """Answer the given question. 
You must conduct reasoning inside <think> and </think> first every time given chat history. 
After reasoning, if you find you lack some knowledge, you can call a tool from [segment, narrate, track] by <tool> query </tool> and it will return the information between <information> and </information>.
You can use tools as many times as your want. If you find no further external knowledge needed, you can provide the answer inside <answer> and </answer> after another thinking.


The tools you can use are:
{
    "name": "segment",
    "description": "Use this tool to identify objects of interest in the video.",
    "arguments": {
        "type": "object",
        "properties": {
            "num_scan_frames": {
                "type": "int",
                "description": "Number of frames to sample for most complete object recognition."
            }
        },
        "required": ["num_scan_frames"]
    }
}
{
    "name": "narrate",
    "description": "Use this tool to get rough scene description.",
    "arguments": {
        "type": "object",
        "properties": {
            "objects": {
                "type": "list",
                "description": "A list of all object name strings."
            }
        },
        "required": ["objects"]
    }
}
{
    "name": "track",
    "description": "Use this tool to track object state changes across frames in the video.",
    "arguments": {
        "type": "object",
        "properties": {
            "fps": {
                "type": "int",
                "description": "Number of frames per second for state comparison, within range 2-10."
            }
        },
        "required": ["fps"]
    }
}


For example, if you want to follow a pipeline of object recognition, narration, and tracking, you can use the following tool:
<tool>
{
    "name": "segment",
    "arguments": {
        "num_scan_frames": 5
    }
}
</tool>

<tool>
{
    "name": "narrate",
    "arguments": {
        "objects": ["robotic gripper", "ball"]
    }
}
</tool>

<tool>
{
    "name": "track",
    "arguments": {
        "fps": 3
    }
}
</tool>


If you want to give the final answer, follow the instruction to give your answer in JSON format:
<answer>
Your answer in JSON format
</answer>
For reasoning_trace, you should follow the 6-step to analyze the anomalies: observation, expectation, comparison, causation, classification, and severity. Each step's output should be clearly marked in the reasoning_trace.


IMPORTANT: You should always think before giving an action, i.e., calling a tool or providing the answer. You can call multiple tools in multiple rounds, with each round containing either a thinking with a tool call, or a thinking with an answer. In each round, your response should ONLY be quoted by <think> & <tool>, or <think> & <answer>. DO NOT generate <information> as it should be provided by the environment.
"""


INSTRUCTION_PROMPT = """You are an expert anomaly detection system for industrial processes.
You are given the video to be analyzed.
Your role is to fully analyze all aspects of anomalies.
Output your answer as JSON:
{{
  "reasoning_trace": "",
  "anomalies": [
    {{
      "anomaly_type": "your chosen type (free-form)",
      "anomaly_subtype": "your chosen subtype (free-form)",
      "severity": "none/low/medium/high/critical",
      "description": "...",
      "start_frame": int,
      "end_frame": int,
      "confidence": 0.0-1.0
    }}
  ],
  "overall_confidence": 0.0-1.0,
  "summary": "one paragraph anomaly summary"
}}"""


# ---------------------------------------------------------------------------
# Utility: suppress stdout/stderr
# ---------------------------------------------------------------------------

@contextmanager
def suppress_output(verbose: bool):
    if verbose:
        yield
        return
    import warnings, logging as _logging
    sys.stdout.flush(); sys.stderr.flush()
    orig_out = sys.stdout.fileno(); orig_err = sys.stderr.fileno()
    saved_out = os.dup(orig_out);   saved_err = os.dup(orig_err)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _logging.disable(_logging.CRITICAL)
        try:
            with open(os.devnull, "w") as fnull:
                os.dup2(fnull.fileno(), orig_out)
                os.dup2(fnull.fileno(), orig_err)
                yield
        finally:
            os.dup2(saved_out, orig_out); os.dup2(saved_err, orig_err)
            os.close(saved_out);          os.close(saved_err)
            _logging.disable(_logging.NOTSET)


# ---------------------------------------------------------------------------
# NVMe path helpers  (identical logic to pipe_IPAD.py)
# ---------------------------------------------------------------------------

def _unique_stem(seq_dir: str) -> str:
    parts = Path(seq_dir).resolve().parts
    if "IPAD_dataset" in parts:
        idx = parts.index("IPAD_dataset")
        rel = parts[idx + 1:]
        if rel:
            return "_".join(rel)
    p = Path(seq_dir).resolve()
    return f"{p.parent.name}_{p.name}"


def _nvme_rel(seq_dir: str, vqa_metadata: Dict) -> Tuple[Path, str]:
    for key in (str(seq_dir), str(Path(seq_dir).resolve())):
        entry = vqa_metadata.get(key)
        if entry:
            parts = Path(entry["video_path"]).parts
            for marker in ("IPAD", "IPAD_dataset"):
                if marker in parts:
                    idx = parts.index(marker)
                    rel = Path(*parts[idx:])
                    return rel.parent, rel.name
            p = Path(entry["video_path"])
            if p.is_absolute():
                stripped = p.parts[1:]
                p = Path(*stripped) if stripped else Path(".")
            return p.parent, p.name

    parts = Path(seq_dir).resolve().parts
    for marker in ("IPAD", "IPAD_dataset"):
        if marker in parts:
            idx = parts.index(marker)
            rel = Path(*parts[idx:])
            return rel.parent, rel.name
    return Path(Path(seq_dir).parent.name), Path(seq_dir).name


def _mask_nvme_dir(seq_dir: str, vqa_metadata: Dict) -> Path:
    parent, stem = _nvme_rel(seq_dir, vqa_metadata)
    return SEGMENT_ROOT / parent / f"{stem}_mask"


def _pred_nvme_dir(seq_dir: str, vqa_metadata: Dict) -> Path:
    parent, stem = _nvme_rel(seq_dir, vqa_metadata)
    return TRACK_ROOT / parent / stem


def _report_nvme_path(seq_dir: str, vqa_metadata: Dict) -> Path:
    parent, stem = _nvme_rel(seq_dir, vqa_metadata)
    return ORCHESTRATOR_ROOT / parent / f"{stem}_report.json"


def _chat_log_path(seq_dir: str, vqa_metadata: Dict) -> Path:
    parent, stem = _nvme_rel(seq_dir, vqa_metadata)
    return CHAT_LOG_ROOT / parent / f"{stem}.json"


# ---------------------------------------------------------------------------
# Frame loading helpers
# ---------------------------------------------------------------------------

def _load_frames_from_dir(
    frames_dir: str,
    sample_interval: int = 1,
    max_frames: int = MAX_VISION_FRAMES,
) -> List[Tuple[int, np.ndarray]]:
    """Load up to `max_frames` evenly-spaced frames from a directory."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_files = sorted(p for p in Path(frames_dir).iterdir() if p.suffix.lower() in exts)
    if not all_files:
        return []

    # First apply the sample interval, then subsample to max_frames
    sampled = [f for i, f in enumerate(all_files) if i % sample_interval == 0]
    if len(sampled) > max_frames:
        step = (len(sampled) - 1) / (max_frames - 1)
        sampled = [sampled[round(i * step)] for i in range(max_frames)]

    frames = []
    for f in sampled:
        if HAS_CV2:
            img = cv2.imread(str(f))
            if img is not None:
                frames.append((all_files.index(f), cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        else:
            img = np.array(Image.open(f).convert("RGB"))
            frames.append((all_files.index(f), img))
    return frames


# ---------------------------------------------------------------------------
# Shared model registry
# ---------------------------------------------------------------------------
# Models are loaded once at startup and shared (read-only) across all worker
# threads.  A per-model lock serialises forward passes on the same GPU so that
# two threads never issue concurrent CUDA kernels on the same device.

class ModelRegistry:
    """
    Singleton holding the three heavyweight models.

    Attributes
    ----------
    main_vlm_model, main_vlm_processor : main agentic VLM on MAIN_VLM_DEVICE
    tool_vlm_model, tool_vlm_processor : tool VLM on TOOL_VLM_DEVICE
    sam3_segmenter                     : SAM3 on SAM_DEVICE

    Locks
    -----
    main_vlm_lock  – serialises calls that use main_vlm_model
    tool_vlm_lock  – serialises calls that use tool_vlm_model
    sam3_lock      – serialises calls that use sam3_segmenter
    """

    def __init__(self):
        self.main_vlm_model:      Optional[Any] = None
        self.main_vlm_processor:  Optional[Any] = None
        self.tool_vlm_model:      Optional[Any] = None
        self.tool_vlm_processor:  Optional[Any] = None
        self.sam3_segmenter:      Optional[Any] = None
        self._segment_mod:         Optional[Any] = None

        self.main_vlm_lock = threading.Lock()
        self.tool_vlm_lock = threading.Lock()
        self.sam3_lock     = threading.Lock()

    # ------------------------------------------------------------------
    # Loaders (called once from main thread before workers start)
    # ------------------------------------------------------------------

    def load_main_vlm(self, model_id: str, hf_token: Optional[str] = None):
        logger.info(f"Loading main VLM ({model_id}) with device_map=auto …")
        kw = dict(torch_dtype=torch.bfloat16, device_map="auto")
        if hf_token:
            kw["token"] = hf_token
        pkw = {}
        if hf_token:
            pkw["token"] = hf_token
        # self.main_vlm_processor = AutoProcessor.from_pretrained(model_id, **pkw)
        # self.main_vlm_model     = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kw)
        self.main_vlm_processor = AutoProcessor.from_pretrained(model_id)
        self.main_vlm_model     = Qwen3VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
        self.main_vlm_model.eval()
        logger.info("Main VLM ready.")

    def load_tool_vlm(self, model_id: str, hf_token: Optional[str] = None):
        # logger.info(f"Loading tool VLM with device_map=auto …")
        # self.tool_vlm_model, self.tool_vlm_processor = QwenSingleton.get_model_and_processor()
        # logger.info("Tool VLM ready.")
        pass

    def load_sam3(self, vlm_mask_script: str, verbose: bool = False):
        """Load SAM3 via the segment module."""
        logger.info("Loading SAM3 …")
        annotate_dir = str(Path(vlm_mask_script).parent)
        if annotate_dir not in sys.path:
            sys.path.insert(0, annotate_dir)
        spec = importlib.util.spec_from_file_location(
            "vlm_mask_grounded_org", vlm_mask_script
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._segment_mod = mod

        if hasattr(mod, "SAM3Segmenter"):
            with suppress_output(verbose):
                segmenter = mod.SAM3Segmenter()
                segmenter._ensure_loaded()
            self.sam3_segmenter = segmenter
        logger.info("SAM3 ready.")


# Global singleton – populated in main() before workers start.
_REGISTRY: Optional[ModelRegistry] = None


# ---------------------------------------------------------------------------
# Tool backend (wraps pipe_IPAD.py logic in-process)
# ---------------------------------------------------------------------------

class ToolBackend:
    """
    Executes the three VAD tools (segment / narrate / track) for one IPAD sample.

    Uses models from the global ModelRegistry (already loaded on their
    respective GPUs).  All segment/2 artefacts land in local /tmp scratch.
    """

    def __init__(
        self,
        base_dir: str,
        config_path: str,
        verbose: bool = False,
        vlm_model: str = "qwen",
    ):
        self.base_dir    = Path(base_dir)
        self.config_path = config_path
        self.verbose     = verbose
        self.vlm_model   = vlm_model

        self.vlm_mask_script  = str(self.base_dir / "annotate" / "vlm_mask_grounded_org.py")
        self.quick_run_script = str(self.base_dir / "quick_run.py")
        self.project_root     = self.base_dir

        # Per-sample mutable state (reset by prepare_sample)
        self.seq_dir:          str            = ""
        self.local_frames_dir: str            = ""
        self.stem:             str            = ""
        self.mask_path:        str            = ""
        self.mask_frame_id:    int            = 0
        self.detected_objects: List[str]      = []
        self.narrate:          str            = ""
        self.dynamic_fps:      Optional[int]  = None
        self.pred_name:        str            = ""
        self.src_pred_path:    str            = ""
        self.jpeg_images_dir:  str            = ""
        self.pred_out_dir:     str            = ""

    # ------------------------------------------------------------------
    # Convenience accessors into the global registry
    # ------------------------------------------------------------------

    @property
    def _reg(self) -> ModelRegistry:
        assert _REGISTRY is not None, "ModelRegistry not initialised."
        return _REGISTRY

    @property
    def _segment_mod(self):
        return self._reg._segment_mod

    # ------------------------------------------------------------------
    # Sample initialisation
    # ------------------------------------------------------------------

    def prepare_sample(self, seq_dir: str):
        """
        Sets up local tmp frames directory for a new sample.
        Must be called before any tool is executed for that sample.
        """
        self.seq_dir = seq_dir
        self.stem    = _unique_stem(seq_dir)

        # Reset per-sample state
        self.mask_path        = ""
        self.mask_frame_id    = 0
        self.detected_objects = []
        self.narrate          = ""
        self.dynamic_fps      = None
        self.pred_name        = ""
        self.src_pred_path    = ""
        self.jpeg_images_dir  = ""
        self.pred_out_dir     = ""

        # Create fresh local tmp frames dir (unique per thread via stem+pid+tid)
        tid       = threading.get_ident()
        tmp_label = f"stvad_{self.stem}_{os.getpid()}_{tid}"
        tmp_parent = Path(tempfile.mkdtemp(prefix=tmp_label + "_"))
        local_dir  = tmp_parent / self.stem
        local_dir.mkdir(parents=True, exist_ok=True)

        # Hard-link (or copy) all source frames into local tmp
        exts = {".jpg", ".jpeg", ".png"}
        frame_files = sorted(
            f for f in Path(seq_dir).iterdir() if f.suffix.lower() in exts
        )
        for new_idx, src in enumerate(frame_files):
            dst = local_dir / f"{new_idx:07d}{src.suffix}"
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

        self.local_frames_dir = str(local_dir)
        if self.verbose:
            logger.info(f"[prepare_sample] Linked {len(frame_files)} frames → {local_dir}")

    # ------------------------------------------------------------------
    # Tool: segment
    # ------------------------------------------------------------------

    def tool_recog(self, num_scan_frames: int = 5) -> str:
        """
        Runs segment object detection via vlm_mask_grounded_org.py + SAM3.
        The tool VLM (on TOOL_VLM_DEVICE) is used for object detection;
        SAM3 (on SAM_DEVICE) is used for segmentation.
        Returns a JSON list of detected object strings.
        """
        if not self.local_frames_dir:
            return json.dumps({"error": "prepare_sample() not called."})

        try:
            mod = self._segment_mod
            if mod is None:
                return json.dumps({"error": "segment module not loaded."})

            input_proc = mod.InputProcessor(self.local_frames_dir, None, frame_index=0)
            first_frame_path, _ = input_proc.process()

            # ── Object detection: use tool VLM ──────────────────────────
            detector = mod.VLMObjectDetector(self.vlm_model)
            # Inject the tool VLM model/processor so the detector uses our
            # pre-loaded model instead of re-loading.
            if hasattr(detector, "set_model") and self._reg.tool_vlm_model is not None:
                detector.set_model(
                    self._reg.tool_vlm_model,
                    self._reg.tool_vlm_processor,
                )

            with self._reg.tool_vlm_lock:
                objects = detector.detect_objects(first_frame_path)

            if not objects:
                return json.dumps([])

            self.detected_objects = objects

            # ── SAM3 segmentation ────────────────────────────────────────
            segmenter = self._reg.sam3_segmenter
            with self._reg.sam3_lock:
                best_frame_idx, mask, _ = mod.scan_frames_for_objects(
                    input_proc, objects, segmenter, 
                    num_frames_to_scan=num_scan_frames, threshold=0.1,
                )
            self.mask_frame_id = best_frame_idx

            if not np.any(mask > 0):
                if self.verbose:
                    logger.warning("[segment] SAM3 returned empty mask.")
                return json.dumps(objects)

            # Write mask to NVMe segment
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

            return json.dumps(objects)

        except Exception as e:
            if self.verbose:
                traceback.print_exc()
            return json.dumps({"error": str(e)})

    # ------------------------------------------------------------------
    # Tool: narrate
    # ------------------------------------------------------------------

    def tool_narrate(self, objects: List[str]) -> str:
        """
        Generates a temporal narrate + recommended FPS using the tool VLM.
        Returns a plain-text narrate string.
        """
        if not objects:
            objects = self.detected_objects or ["the objects in the scene"]

        pipe_path = str(self.base_dir / "pipe_IPAD_gen.py")
        if not osp.isfile(pipe_path):
            return "Narrate generation unavailable: pipe_IPAD_gen.py not found."

        spec = importlib.util.spec_from_file_location("pipe_IPAD", pipe_path)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Inject pre-loaded tool VLM if the function supports it
        gen_kwargs: Dict[str, Any] = dict(
            frames_dir=self.local_frames_dir,
            objects=objects,
            vlm_model=self.vlm_model,
            verbose=self.verbose,
        )
        if self._reg.tool_vlm_model is not None:
            gen_kwargs["vlm_model"]     = "qwen"

        with self._reg.tool_vlm_lock:
            narrate, dynamic_fps = mod.generate_narrate_and_fps(**gen_kwargs)

        self.narrate     = narrate
        self.dynamic_fps = dynamic_fps

        if self.verbose:
            logger.info(f"[narrate] FPS={dynamic_fps}  narrate[:100]='{narrate[:100]}'")

        return narrate if narrate else "No narrate generated."

    # ------------------------------------------------------------------
    # Tool: track
    # ------------------------------------------------------------------

    def tool_track(self, fps: int = 3) -> str:
        """
        Runs track TubeletGraph tracking via quick_run.py (subprocess).
        The subprocess inherits the GPU environment; quick_run.py uses its
        own VLM / config and does not share our loaded models.

        State-change extraction mirrors load_prediction() / analyze_state_changes()
        from prompt_vad.py exactly so the VLM receives correctly aggregated data.
        """
        if not self.local_frames_dir:
            return "Error: prepare_sample() not called."
        if not self.mask_path:
            return "Error: run segment first to obtain a segmentation mask."

        effective_fps = fps
        if self.dynamic_fps is not None:
            effective_fps = self.dynamic_fps
        effective_fps = max(2, min(10, effective_fps))

        self.pred_name     = Path(self.local_frames_dir).name
        self.src_pred_path = str(self.project_root / "_pred_out" / self.pred_name)
        self.pred_out_dir  = self.src_pred_path

        cmd = [
            "python3", self.quick_run_script,
            "-c",           self.config_path,
            "--input_dir",  self.local_frames_dir,
            "--input_mask", self.mask_path,
            "--method",     "Ours",
            "--vlm_model",  self.vlm_model,
            "--mask_frame_id", str(self.mask_frame_id),
            "--fps",        str(effective_fps),
        ]

        stdout = None if self.verbose else subprocess.DEVNULL
        stderr = None if self.verbose else subprocess.DEVNULL
        result = subprocess.run(
            cmd, check=False, stdout=stdout, stderr=stderr,
            cwd=str(self.project_root),
        )

        if result.returncode != 0:
            return f"Error: quick_run.py exited with code {result.returncode}."

        # Copy prediction to NVMe track
        dst_pred = _pred_nvme_dir(self.seq_dir, {})
        if osp.exists(self.src_pred_path):
            dst_pred.parent.mkdir(parents=True, exist_ok=True)
            if dst_pred.exists():
                shutil.rmtree(str(dst_pred))
            shutil.copytree(self.src_pred_path, str(dst_pred))

        # ── Aggregate prediction files exactly as load_prediction() does ──
        # This mirrors the logic in prompt_vad.py so the state changes handed
        # to the VLM are identical to what the full pipeline would produce.
        pred_data: Dict[str, Any] = {
            "obj_info":             {},
            "state_changes":        [],
            "state_change_events":  [],
            "prediction":           {},
        }

        pred_path  = Path(self.src_pred_path)
        json_files = sorted(pred_path.glob("*.json"))

        for jf in json_files:
            try:
                data = json.loads(jf.read_text())
            except Exception:
                continue

            stem        = jf.stem                                      # e.g. "0000_1"
            file_obj_id = stem.rsplit("_", 1)[-1] if "_" in stem else stem

            # Merge obj_info (re-keyed by file-derived object ID)
            if isinstance(data.get("obj_info"), dict):
                for _orig_key, obj_data in data["obj_info"].items():
                    pred_data["obj_info"][file_obj_id] = obj_data

            # Merge state_change_events (normalise object_idx)
            for event in data.get("state_change_events", []):
                event["object_idx"] = file_obj_id
                pred_data["state_change_events"].append(event)

            # Merge per-frame prediction masks
            if isinstance(data.get("prediction"), dict):
                for frame_key, frame_masks in data["prediction"].items():
                    pred_data["prediction"].setdefault(frame_key, {})
                    for _orig_obj_key, mask_val in frame_masks.items():
                        pred_data["prediction"][frame_key][file_obj_id] = mask_val

        # Convert state_change_events → normalised state_changes list
        # (mirrors the tail of load_prediction() in prompt_vad.py)
        for event in pred_data["state_change_events"]:
            obj_idx  = event.get("object_idx", "unknown")
            obj_info = pred_data["obj_info"].get(obj_idx, {})
            pred_data["state_changes"].append({
                "obj_id":      obj_idx,
                "obj_name":    obj_info.get("desc", "object"),
                "start_frame": event.get("start_frame", 0),
                "end_frame":   event.get("end_frame",   0),
                "change_type": event.get("change_type", "unknown"),
                "description": event.get("description", ""),
                "severity":    event.get("severity",    "slight"),
            })

        state_changes = pred_data["state_changes"]

        # Also surface obj_info.state_changes stored inside each object block
        # (mirrors analyze_state_changes() fallback in prompt_vad.py)
        for obj_id, obj_data in pred_data["obj_info"].items():
            for change in obj_data.get("state_changes", []):
                state_changes.append({
                    "obj_id":      obj_id,
                    "obj_name":    obj_data.get("desc", "object"),
                    "start_frame": change.get("start_frame", change.get("frame", 0)),
                    "end_frame":   change.get("end_frame",   change.get("frame", 0)),
                    "change_type": change.get("change_type", change.get("type", "unknown")),
                    "description": change.get("description", ""),
                    "severity":    change.get("severity", "slight"),
                })

        # Build the summary returned to the VLM
        summary_parts: List[str] = [
            f"Objects tracked:\n{json.dumps(pred_data['obj_info'], indent=2)}",
            f"State Changes ({len(state_changes)} total):\n{json.dumps(state_changes, indent=2)}",
        ]

        if self.verbose:
            logger.info(
                f"[track] fps={effective_fps}  files={len(json_files)}  "
                f"objects={len(pred_data['obj_info'])}  "
                f"state_changes={len(state_changes)}"
            )

        return "\n\n".join(summary_parts)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup_sample(self):
        # return              # testing!!!
        """Remove all local scratch for the current sample. NVMe untouched."""
        pred_name = self.pred_name or self.stem
        root      = self.project_root

        for target in [
            root / "_custom_dataset" / "JPEGImages" / pred_name,
            root / "_custom_dataset" / "Annotations" / pred_name,
        ]:
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)

        interm = root / "_interm_out"
        if interm.exists():
            for cat in interm.iterdir():
                if not cat.is_dir():
                    continue
                t = cat / pred_name
                if t.exists():
                    shutil.rmtree(t, ignore_errors=True)

        pred_out_root = root / "_pred_out"
        if pred_out_root.is_dir():
            for cand in list(pred_out_root.iterdir()):
                if cand.is_dir() and pred_name in cand.name:
                    shutil.rmtree(cand, ignore_errors=True)

        splits_dir = root / "splits"
        if splits_dir.is_dir():
            sf = splits_dir / f"custom_{pred_name}.txt"
            if sf.exists():
                sf.unlink(missing_ok=True)

        configs_dir = root / "configs"
        if configs_dir.is_dir():
            for cfg in list(configs_dir.iterdir()):
                if cfg.suffix == ".yaml" and cfg.name != "default.yaml" \
                        and pred_name in cfg.name:
                    cfg.unlink(missing_ok=True)

        if self.local_frames_dir:
            tmp_parent = Path(self.local_frames_dir).parent
            if str(tmp_parent).startswith(tempfile.gettempdir()) and tmp_parent.exists():
                shutil.rmtree(tmp_parent, ignore_errors=True)
            elif Path(self.local_frames_dir).exists():
                shutil.rmtree(self.local_frames_dir, ignore_errors=True)

        if self.verbose:
            logger.info(f"[cleanup] Local scratch removed for '{pred_name}'.")


# ---------------------------------------------------------------------------
# Agentic VLM loop
# ---------------------------------------------------------------------------

class AgenticVAD:
    """
    Wraps the main VLM (on MAIN_VLM_DEVICE) in an agentic loop that
    dispatches to ToolBackend.

    One AgenticVAD instance is shared across all worker threads.
    The main_vlm_lock in ModelRegistry serialises forward passes so that
    two threads never issue concurrent CUDA kernels on cuda:0.
    """

    def __init__(
        self,
        config_path: str,
        base_dir: str,
        max_image_size: int = 512,
        sample_interval: int = 10,
        vlm_model_tag: str = "qwen",
        verbose: bool = False,
    ):
        self.config_path      = config_path
        self.base_dir         = base_dir
        self.max_image_size   = max_image_size
        self.sample_interval  = sample_interval
        self.verbose          = verbose
        self.vlm_model_tag    = vlm_model_tag

    # ------------------------------------------------------------------
    # Vision helpers
    # ------------------------------------------------------------------

    def _build_vision_content(self, frames_dir: str) -> List[Dict]:
        """Return a list of {"type":"image","image":PIL.Image} dicts."""
        frames = _load_frames_from_dir(
            frames_dir,
            sample_interval=self.sample_interval,
            max_frames=MAX_VISION_FRAMES,
        )
        content = []
        for _, arr in frames:
            img = Image.fromarray(arr)
            img.thumbnail((self.max_image_size, self.max_image_size), Image.Resampling.LANCZOS)
            content.append({"type": "image", "image": img})
        return content

    # ------------------------------------------------------------------
    # One generation step  (uses main VLM; acquires main_vlm_lock)
    # ------------------------------------------------------------------

    def _generate(self, messages: List[Dict]) -> str:
        """Run one forward pass on the main VLM and return decoded string."""
        reg       = _REGISTRY
        model     = reg.main_vlm_model
        processor = reg.main_vlm_processor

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

        # Serialise forward pass: only one thread may use main VLM at a time.
        with reg.main_vlm_lock:
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    pad_token_id=processor.tokenizer.pad_token_id,
                    eos_token_id=processor.tokenizer.eos_token_id,
                )

        trimmed = [
            out[len(inp):]
            for inp, out in zip(inputs.input_ids, generated_ids)
        ]
        return processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

    # ------------------------------------------------------------------
    # Tool dispatcher
    # ------------------------------------------------------------------

    @staticmethod
    def _dispatch_tool(tool_backend: "ToolBackend", tool_name: str, arguments: Dict) -> str:
        if tool_name == "segment":
            return tool_backend.tool_recog(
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

    # ------------------------------------------------------------------
    # Chat-log serialisation helper
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_messages(messages: List[Dict]) -> List[Dict]:
        """
        Return a JSON-safe copy of the message list.

        PIL.Image objects (injected as vision blocks in the first user turn)
        cannot be serialised by json.dump.  We replace every image block with
        a plain sentinel string so the conversation structure is preserved and
        the log remains human-readable without bloating the file with base64.
        """
        import copy
        serializable: List[Dict] = []
        for msg in messages:
            new_msg = {"role": msg["role"], "content": []}
            for blk in msg.get("content", []):
                if not isinstance(blk, dict):
                    new_msg["content"].append(str(blk))
                    continue
                if blk.get("type") == "image":
                    # Replace the PIL.Image with a lightweight placeholder
                    img_obj = blk.get("image", None)
                    size_str = ""
                    try:
                        size_str = f" size={img_obj.size}" if img_obj is not None else ""
                    except Exception:
                        pass
                    new_msg["content"].append({
                        "type":  "image",
                        "image": f"<PIL.Image{size_str}>",
                    })
                else:
                    # text / tool_result / etc. — deep-copy to avoid aliasing
                    new_msg["content"].append(copy.deepcopy(blk))
            serializable.append(new_msg)
        return serializable

    # ------------------------------------------------------------------
    # Main agentic loop for one sample
    # ------------------------------------------------------------------

    def infer_sample(
        self,
        seq_dir: str,
        vqa_entry: Dict,
        max_turns: int = 7,
    ) -> Dict:
        """
        Run the full agentic pipeline for one IPAD sequence directory.
        Thread-safe: each call creates its own ToolBackend instance.
        """
        # ── Per-sample tool backend ────────────────────────────────────────
        tool_backend = ToolBackend(
            base_dir=self.base_dir,
            config_path=self.config_path,
            verbose=self.verbose,
            vlm_model=self.vlm_model_tag,
        )
        tool_backend.prepare_sample(seq_dir)
        local_frames_dir = tool_backend.local_frames_dir

        # ── Build initial messages ─────────────────────────────────────────
        messages: List[Dict] = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            }
        ]

        vision_blocks = self._build_vision_content(local_frames_dir)
        user_content  = vision_blocks + [{"type": "text", "text": INSTRUCTION_PROMPT}]
        messages.append({"role": "user", "content": user_content})

        if self.verbose:
            logger.info(
                f"[infer_sample] Agentic loop for '{Path(seq_dir).name}' "
                f"({len(vision_blocks)} vision frames)"
            )

        # ── Agentic loop ───────────────────────────────────────────────────
        final_answer: Optional[Dict] = None
        turn_count = 0

        while turn_count < max_turns:
            turn_count += 1
            if self.verbose:
                logger.info(f"  --- Turn {turn_count}/{max_turns} [{Path(seq_dir).name}] ---")

            response_text = self._generate(messages)

            if self.verbose:
                preview = response_text[:300].replace("\n", " ")
                logger.info(f"  [VLM] {preview}{'…' if len(response_text) > 300 else ''}")

            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": response_text.strip()}],
            })

            # ── Tool call? ─────────────────────────────────────────────────
            tool_match = re.search(r"<tool>\s*(.*?)\s*</tool>", response_text, re.DOTALL)
            if tool_match:
                raw_json = tool_match.group(1).strip()
                try:
                    tool_data = json.loads(raw_json)
                    tool_name = tool_data.get("name", "")
                    tool_args = tool_data.get("arguments", {})
                except json.JSONDecodeError:
                    info_result = "Error: could not parse tool call JSON."
                else:
                    if self.verbose:
                        logger.info(f"  [Tool] '{tool_name}' args={tool_args}")
                    info_result = self._dispatch_tool(tool_backend, tool_name, tool_args)
                    if self.verbose:
                        preview = str(info_result)[:200].replace("\n", " ")
                        logger.info(f"  [Tool result] {preview}{'…' if len(str(info_result)) > 200 else ''}")

                messages.append({
                    "role": "user",
                    "content": [{"type": "text",
                                 "text": f"<information>{info_result}</information>"}],
                })
                continue

            # ── Final answer? ──────────────────────────────────────────────
            answer_match = re.search(r"<answer>\s*(.*?)\s*</answer>", response_text, re.DOTALL)
            if answer_match:
                raw_answer = answer_match.group(1).strip()
                raw_answer = re.sub(r"^```(?:json)?\s*", "", raw_answer)
                raw_answer = re.sub(r"\s*```$",           "", raw_answer)
                try:
                    final_answer = json.loads(raw_answer)
                except json.JSONDecodeError:
                    final_answer = {
                        "error":    "Failed to parse answer JSON.",
                        "raw_text": raw_answer,
                    }
                break

            if self.verbose:
                logger.warning("  [loop] No <tool> or <answer> found. Stopping.")
            break

        # ── Fallback ───────────────────────────────────────────────────────
        if final_answer is None:
            final_answer = {
                "reasoning_trace":  "Max turns reached without explicit answer.",
                "anomalies":        [],
                "overall_confidence": 0.0,
                "summary":          "Inference did not converge within the turn limit.",
            }

        # ── Persist orchestrator report ─────────────────────────────────────────
        report_path = _report_nvme_path(seq_dir, vqa_entry)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        full_report = {
            "prediction_name":  tool_backend.pred_name,
            "anomaly_detected": bool(final_answer.get("anomalies")),
            "num_anomalies":    len(final_answer.get("anomalies", [])),
            "overall_severity": (
                final_answer["anomalies"][-1].get("severity", "none")
                if final_answer.get("anomalies") else "none"
            ),
            **final_answer,
        }
        with open(report_path, "w") as fh:
            json.dump(full_report, fh, indent=4)

        # ── Persist chat log ───────────────────────────────────────────────
        # PIL.Image objects in vision blocks cannot be JSON-serialised; strip
        # them to a placeholder string so the log is always valid JSON.
        chat_log_path = _chat_log_path(seq_dir, vqa_entry)
        chat_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(chat_log_path, "w") as fh:
            json.dump(self._serialize_messages(messages), fh, indent=4)

        if self.verbose:
            logger.info(f"  [NVMe] Report  → {report_path}")
            logger.info(f"  [NVMe] ChatLog → {chat_log_path}")

        # ── Clean local scratch ────────────────────────────────────────────
        tool_backend.cleanup_sample()

        return {
            "success":          True,
            "seq_dir":          seq_dir,
            "report_path":      str(report_path),
            "anomaly_detected": full_report["anomaly_detected"],
            "turns_used":       turn_count,
            "final_answer":     final_answer,
        }


# ---------------------------------------------------------------------------
# Worker function called by the thread pool
# ---------------------------------------------------------------------------

def _worker(
    pipeline:    "AgenticVAD",
    seq_dir:     Path,
    vqa_metadata: Dict,
    max_turns:   int,
    verbose:     bool,
) -> Dict:
    """Thread entry point for processing one sequence."""
    vp          = seq_dir
    sample_entry = (
        vqa_metadata.get(str(vp))
        or vqa_metadata.get(str(vp.resolve()))
        or {"video_path": str(vp)}
    )
    try:
        result = pipeline.infer_sample(
            seq_dir=str(vp),
            vqa_entry=sample_entry,
            max_turns=max_turns,
        )
        return result
    except Exception as e:
        if verbose:
            traceback.print_exc()
        try:
            # Best-effort cleanup even on crash
            # (ToolBackend was created inside infer_sample so we can't reach it here;
            #  leftover /tmp dirs are cleaned by OS eventually.)
            pass
        except Exception:
            pass
        return {
            "success":  False,
            "seq_dir":  str(vp),
            "error":    str(e),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Agentic Tool-Use Inference Pipeline for the IPAD Dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--vqa_data",        required=True)
    p.add_argument("--config",          required=True)
    p.add_argument("--model_id",        default="/projects/bgiv/qilong/Qwen3-VL-8B-VQA-SFT")
    p.add_argument("--tool_model_id",   default="qwen",
                   help="Model ID for the tool VLM. Defaults to --model_id.")
    p.add_argument("--hf_token",        default=None)
    p.add_argument("--split",           default="test")
    p.add_argument("--sample_interval", type=int, default=10)
    p.add_argument("--max_image_size",  type=int, default=512)
    p.add_argument("--max_turns",       type=int, default=5)
    p.add_argument("--num_workers",     type=int, default=1,
                   help="Number of parallel inference threads (default: 1). "
                        "Each worker runs its own agentic loop; all share the "
                        "pre-loaded GPU models via locks.")
    p.add_argument("--output_file",     default="inference_results.jsonl")
    p.add_argument("--base_dir",        default=None)
    p.add_argument("--vlm_tool_model",  default="qwen", choices=["openai", "qwen"])
    p.add_argument("--subset",  default=None)
    p.add_argument("-v", "--verbose",   action="store_true")
    return p


def main():
    global _REGISTRY

    args         = get_parser().parse_args()
    base_dir     = args.base_dir or osp.dirname(osp.abspath(__file__))
    tool_model_id = args.tool_model_id or args.model_id

    # ── Create NVMe roots ──────────────────────────────────────────────────
    for root in (SEGMENT_ROOT, TRACK_ROOT, ORCHESTRATOR_ROOT, CHAT_LOG_ROOT):
        root.mkdir(parents=True, exist_ok=True)

    # ── Load all models once (main thread, before any workers start) ───────
    _REGISTRY = ModelRegistry()

    vlm_mask_script = str(Path(base_dir) / "annotate" / "vlm_mask_grounded_org.py")

    _REGISTRY.load_main_vlm(args.model_id,    hf_token=args.hf_token)
    _REGISTRY.load_tool_vlm(tool_model_id,    hf_token=args.hf_token)
    _REGISTRY.load_sam3(vlm_mask_script,      verbose=args.verbose)

    # ── Load VQA metadata ──────────────────────────────────────────────────
    logger.info(f"Reading VQA file: {args.vqa_data}")
    vqa_metadata: Dict[str, Dict] = {}
    try:
        with open(args.vqa_data, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                vp   = data.get("video_path", "")
                if not vp:
                    continue
                vqa_metadata[vp]                        = data
                vqa_metadata[str(Path(vp).resolve())]  = data
    except Exception as e:
        logger.error(f"Error reading VQA file: {e}")
        sys.exit(1)

    logger.info(f"Loaded {len(vqa_metadata) // 2} VQA entries.")

    # ── Discover image-sequence directories ───────────────────────────────
    seen_dirs: set       = set()
    seq_dirs:  List[Path] = []

    for vp_str, entry in vqa_metadata.items():
        if entry.get("split") != args.split:
            continue
        vp = Path(vp_str).resolve()
        if str(vp) in seen_dirs:
            continue
        if not vp.is_dir():
            continue
        has_images = (
            any(vp.glob("*.jpg"))
            or any(vp.glob("*.jpeg"))
            or any(vp.glob("*.png"))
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

    # ── Build pipeline (stateless — shared by all worker threads) ──────────
    pipeline = AgenticVAD(
        config_path=args.config,
        base_dir=base_dir,
        max_image_size=args.max_image_size,
        sample_interval=args.sample_interval,
        vlm_model_tag=args.vlm_tool_model,
        verbose=args.verbose,
    )

    # ── Skip already-processed samples ────────────────────────────────────
    pending: List[Path] = []
    for vp in seq_dirs:
        rpt = _report_nvme_path(str(vp), vqa_metadata)
        if rpt.is_file():
            if args.verbose:
                logger.info(f"[SKIP] {rpt.name} already exists.")
            continue
        
        # # testing!!!
        # if "S02/testing/frames/06" not in str(vp):
        #     continue
        # if len(pending) > 0:
        #     break

        if args.subset and args.subset not in str(vp):
            continue

        pending.append(vp)

    logger.info(f"{len(pending)} sequence(s) to process  "
                f"({len(seq_dirs) - len(pending)} already done).")

    if not pending:
        logger.info("Nothing to do.")
        return

    # ── Parallel inference with a thread pool ─────────────────────────────
    failed:    List[Path] = []
    succeeded: int        = 0

    num_workers = min(args.num_workers, len(pending))
    logger.info(f"Launching {num_workers} worker thread(s).")

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_vp = {
            executor.submit(
                _worker,
                pipeline, vp, vqa_metadata, args.max_turns, args.verbose,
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
            vp     = future_to_vp[future]
            result = future.result()          # never raises — _worker catches all

            if result.get("success"):
                succeeded += 1
                if args.verbose:
                    logger.info(
                        f"  [OK] {Path(result['seq_dir']).name}  "
                        f"turns={result['turns_used']}  "
                        f"anomaly={result['anomaly_detected']}"
                    )
            else:
                failed.append(vp)
                logger.error(
                    f"  [ERROR] {Path(result['seq_dir']).name}: "
                    f"{result.get('error', 'unknown')}"
                )

    # ── Summary ────────────────────────────────────────────────────────────
    total = len(pending)
    logger.info(f"\n{'='*60}")
    logger.info(f"Done.  {succeeded}/{total} succeeded.")

    if failed:
        logger.warning(f"{len(failed)} failure(s):")
        for ff in failed:
            logger.warning(f"  {ff}")
        sys.exit(1)


if __name__ == "__main__":
    main()
    