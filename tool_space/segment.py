import os
import re
import json
import shutil
import tempfile
import numpy as np
from pathlib import Path
from PIL import Image
from typing import List, Tuple, Optional, Dict
from tool_space.model import ToolModel


class InputProcessor:
    VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    def __init__(
        self, input_path: str, output_dir: Optional[str] = None, frame_index: int = 0
    ):
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir) if output_dir else None
        self.frame_index = frame_index
        self.input_type = self._detect_input_type()
        self.temp_dir = None
        self.frames_dir = None
        self.first_frame_path = None
        self.selected_frame_path = None
        self.video_name = None
        self.fps = 30.0
        self.num_frames = 0

    def _detect_input_type(self) -> str:
        if self.input_path.is_dir():
            return "folder"
        elif self.input_path.suffix.lower() in self.VIDEO_EXTENSIONS:
            return "video"
        elif self.input_path.suffix.lower() in self.IMAGE_EXTENSIONS:
            return "image"
        else:
            raise ValueError(f"Unknown input type: {self.input_path}")

    def process(self) -> Tuple[str, str]:
        print(f"\nInput type: {self.input_type}")
        print(f"Input path: {self.input_path}")
        if self.frame_index > 0:
            print(f"Using frame index: {self.frame_index}")
        if self.input_type == "video":
            return self._process_video()
        elif self.input_type == "folder":
            return self._process_folder()
        else:
            return self._process_image()

    def _process_video(self) -> Tuple[str, str]:
        import cv2

        self.video_name = self.input_path.stem
        if self.output_dir:
            self.frames_dir = self.output_dir / "JPEGImages" / self.video_name
        else:
            self.temp_dir = tempfile.mkdtemp(prefix="sam3_frames_")
            self.frames_dir = Path(self.temp_dir) / "JPEGImages" / self.video_name
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(self.input_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.input_path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Video: {self.input_path.name}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {self.fps:.2f}")
        print(f"  Total frames: {total_frames}")
        print(f"  Extracting frames to: {self.frames_dir}")
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_path = self.frames_dir / f"{frame_idx:07d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"    Extracted {frame_idx}/{total_frames} frames...")
        cap.release()
        self.num_frames = frame_idx
        print(f"  ✓ Extracted {frame_idx} frames")
        self.first_frame_path = self.frames_dir / "0000000.jpg"
        selected_idx = min(self.frame_index, frame_idx - 1) if frame_idx > 0 else 0
        self.selected_frame_path = self.frames_dir / f"{selected_idx:07d}.jpg"
        if selected_idx != 0:
            print(f"  Using frame {selected_idx} for object detection/segmentation")
        return (str(self.selected_frame_path), str(self.frames_dir))

    def _process_folder(self) -> Tuple[str, str]:
        self.video_name = self.input_path.name
        self.frames_dir = self.input_path
        image_files = []
        for ext in self.IMAGE_EXTENSIONS:
            image_files.extend(self.input_path.glob(f"*{ext}"))
            image_files.extend(self.input_path.glob(f"*{ext.upper()}"))
        if not image_files:
            raise ValueError(f"No image files found in {self.input_path}")
        image_files = sorted(image_files, key=lambda x: x.name)
        self.num_frames = len(image_files)
        print(f"Folder: {self.input_path}")
        print(f"  Found {self.num_frames} frames")
        self.first_frame_path = image_files[0]
        selected_idx = min(self.frame_index, len(image_files) - 1)
        self.selected_frame_path = image_files[selected_idx]
        if selected_idx != 0:
            print(f"  Using frame {selected_idx} for object detection/segmentation")
        if self.output_dir:
            new_frames_dir = self.output_dir / "JPEGImages" / self.video_name
            if new_frames_dir != self.frames_dir:
                new_frames_dir.mkdir(parents=True, exist_ok=True)
                print(f"  Copying frames to: {new_frames_dir}")
                for i, frame_path in enumerate(image_files):
                    new_path = new_frames_dir / f"{i:07d}.jpg"
                    if frame_path.suffix.lower() in {".jpg", ".jpeg"}:
                        shutil.copy2(frame_path, new_path)
                    else:
                        img = Image.open(frame_path).convert("RGB")
                        img.save(new_path, "JPEG", quality=95)
                self.frames_dir = new_frames_dir
                self.first_frame_path = new_frames_dir / "0000000.jpg"
                self.selected_frame_path = new_frames_dir / f"{selected_idx:07d}.jpg"
        return (str(self.selected_frame_path), str(self.frames_dir))

    def _process_image(self) -> Tuple[str, str]:
        self.video_name = self.input_path.stem
        self.first_frame_path = self.input_path
        self.selected_frame_path = self.input_path
        self.num_frames = 1
        print(f"Image: {self.input_path}")
        if self.output_dir:
            self.frames_dir = self.output_dir / "JPEGImages" / self.video_name
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            new_path = self.frames_dir / "0000000.jpg"
            if self.input_path.suffix.lower() in {".jpg", ".jpeg"}:
                shutil.copy2(self.input_path, new_path)
            else:
                img = Image.open(self.input_path).convert("RGB")
                img.save(new_path, "JPEG", quality=95)
            self.first_frame_path = new_path
            self.selected_frame_path = new_path
        else:
            self.frames_dir = self.input_path.parent
        return (str(self.selected_frame_path), str(self.frames_dir))

    def get_frame_path(self, frame_idx: int) -> Optional[str]:
        if self.frames_dir is None:
            return None
        frame_path = Path(self.frames_dir) / f"{frame_idx:07d}.jpg"
        if frame_path.exists():
            return str(frame_path)
        return None

    def cleanup(self):
        if self.temp_dir and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
            print(f"\nCleaned up temporary directory: {self.temp_dir}")

    def get_annotation_dir(self) -> Path:
        if self.output_dir:
            return self.output_dir / "Annotations" / self.video_name
        elif self.frames_dir:
            return Path(self.frames_dir).parent.parent / "Annotations" / self.video_name
        else:
            return Path(self.first_frame_path).parent


def get_vos_palette() -> List[int]:
    palette = [0, 0, 0]
    colors = [
        [128, 0, 0],
        [0, 128, 0],
        [128, 128, 0],
        [0, 0, 128],
        [128, 0, 128],
        [0, 128, 128],
        [128, 128, 128],
        [64, 0, 0],
        [192, 0, 0],
        [64, 128, 0],
        [192, 128, 0],
        [64, 0, 128],
    ]
    for i in range(1, 255):
        if i <= len(colors):
            palette.extend(colors[i - 1])
        else:
            palette.extend(
                [(i * 67 + 100) % 256, (i * 137 + 80) % 256, (i * 37 + 120) % 256]
            )
    palette.extend([255, 255, 255])
    return palette


def save_vos_mask(mask: np.ndarray, output_path: str) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_img = Image.fromarray(mask.astype(np.uint8), mode="P")
    mask_img.putpalette(get_vos_palette())
    mask_img.save(str(output_path))


class VLMObjectDetector:
    DETECTION_PROMPT = """Analyze this image and list ALL distinct objects/items visible.

For each object, provide a SHORT, SPECIFIC description that could be used to identify it.
Focus on:
- Main objects (not background elements)
- Objects that could be tracked in a video
- Use specific descriptions (e.g., "red apple" not just "fruit")

Return ONLY a JSON array of object descriptions, nothing else.
Example format: ["red apple being cut", "kitchen knife with black handle", "green cutting board", "whole red apple"]

Be specific and descriptive. List each distinct object separately."""

    def __init__(self, vlm_type="qwen"):
        if vlm_type != "qwen":
            raise ValueError("Only the local Qwen tool model is supported")
        self.vlm_type = vlm_type

    def detect_objects(self, image_path):
        return self._detect_with_qwen(image_path)

    def _detect_with_qwen(self, image_path: str) -> List[str]:
        import torch
        from tool_space.model import ToolModel

        model, processor = ToolModel.get_model_and_processor()
        abs_image_path = os.path.abspath(image_path)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": abs_image_path},
                    {"type": "text", "text": self.DETECTION_PROMPT},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = model.device
        inputs = {
            k: v.to(device) if hasattr(v, "to") else v for (k, v) in inputs.items()
        }
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for (in_ids, out_ids) in zip(inputs["input_ids"], outputs)
        ]
        response_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return self._parse_object_list(response_text)

    def _parse_object_list(self, response: str) -> List[str]:
        try:
            match = re.search("\\[.*?\\]", response, re.DOTALL)
            if match:
                objects = json.loads(match.group())
                if isinstance(objects, list):
                    return [str(obj).strip() for obj in objects if obj]
        except json.JSONDecodeError:
            pass
        lines = response.strip().split("\n")
        objects = []
        for line in lines:
            line = re.sub("^[\\d\\.\\-\\*\\•]+\\s*", "", line.strip())
            line = re.sub('^"(.*)"$', "\\1", line)
            if line and len(line) > 2 and (len(line) < 100):
                objects.append(line)
        return objects


def _build_sam3_image_model(**kwargs):
    import importlib.util as _ilu
    import os as _os

    _helper = _os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)), "sam3_checkpoint.py"
    )
    _spec = _ilu.spec_from_file_location("sam3_checkpoint", _helper)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    return _mod.build_sam3_image_model_local(**kwargs)


class SAM3Segmenter:
    PROMPT_VARIATIONS = {
        "gripper": [
            "robot gripper",
            "robotic arm",
            "metal gripper",
            "parallel gripper",
            "robot end effector",
        ],
        "metallic": ["metal", "silver", "aluminum", "steel"],
        "robotic": ["robot", "mechanical", "automated"],
    }

    def __init__(self):
        self._model = None
        self._processor = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        print("\nLoading SAM3 model...")
        try:
            from sam3.model.sam3_image_processor import Sam3Processor

            self._model = _build_sam3_image_model()
            self._processor = Sam3Processor(self._model)
            print("✓ SAM3 loaded successfully")
        except ImportError:
            raise RuntimeError(
                "SAM3 not installed. Install with:\n  git clone https://github.com/facebookresearch/sam3.git\n  cd sam3 && pip install -e .\n  huggingface-cli login"
            )

    def _generate_prompt_variations(self, prompt: str) -> List[str]:
        variations = [prompt]
        prompt_lower = prompt.lower()
        for keyword, alternatives in self.PROMPT_VARIATIONS.items():
            if keyword in prompt_lower:
                for alt in alternatives:
                    variations.append(prompt_lower.replace(keyword, alt))
        words = prompt.split()
        if len(words) > 2:
            variations.append(" ".join(words[-2:]))
            variations.append(" ".join(words[:2]))
        return list(dict.fromkeys(variations))

    def segment(
        self,
        image_path: str,
        object_prompts: List[str],
        threshold: float = 0.3,
        retry_with_variations: bool = True,
        min_threshold: float = 0.1,
    ) -> Tuple[np.ndarray, Dict]:
        self._ensure_loaded()
        image = Image.open(image_path).convert("RGB")
        H, W = np.array(image).shape[:2]
        state = self._processor.set_image(image)
        combined_mask = np.zeros((H, W), dtype=np.uint8)
        obj_id = 1
        segmented_objects = []
        failed_objects = []
        for prompt in object_prompts:
            print(f"  Segmenting: '{prompt}'...")
            found = False
            best_mask = None
            best_score = 0
            best_prompt = prompt
            prompts_to_try = [prompt]
            if retry_with_variations:
                prompts_to_try = self._generate_prompt_variations(prompt)
            for try_prompt in prompts_to_try:
                if found:
                    break
                try:
                    output = self._processor.set_text_prompt(
                        state=state, prompt=try_prompt
                    )
                    masks = output["masks"]
                    scores = output["scores"]
                    if hasattr(scores, "cpu"):
                        scores = scores.cpu().numpy()
                    for i, score in enumerate(scores):
                        if score >= threshold:
                            mask = masks[i]
                            if hasattr(mask, "cpu"):
                                mask = mask.cpu().numpy()
                            if mask.ndim == 3:
                                mask = mask.squeeze()
                            if score > best_score:
                                best_mask = mask
                                best_score = float(score)
                                best_prompt = try_prompt
                                found = True
                        elif score >= min_threshold and score > best_score:
                            mask = masks[i]
                            if hasattr(mask, "cpu"):
                                mask = mask.cpu().numpy()
                            if mask.ndim == 3:
                                mask = mask.squeeze()
                            best_mask = mask
                            best_score = float(score)
                            best_prompt = try_prompt
                except Exception as e:
                    if try_prompt == prompt:
                        print(f"    ✗ Error: {e}")
            if found:
                combined_mask[best_mask > 0.5] = obj_id
                segmented_objects.append(
                    {
                        "id": obj_id,
                        "prompt": prompt,
                        "matched_prompt": best_prompt,
                        "score": best_score,
                        "pixels": int(np.sum(best_mask > 0.5)),
                    }
                )
                if best_prompt != prompt:
                    print(
                        f"    ✓ Found with '{best_prompt}' (score: {best_score:.3f}) -> Object ID {obj_id}"
                    )
                else:
                    print(
                        f"    ✓ Found (score: {best_score:.3f}) -> Object ID {obj_id}"
                    )
                obj_id += 1
            elif best_mask is not None and best_score >= min_threshold:
                combined_mask[best_mask > 0.5] = obj_id
                segmented_objects.append(
                    {
                        "id": obj_id,
                        "prompt": prompt,
                        "matched_prompt": best_prompt,
                        "score": best_score,
                        "pixels": int(np.sum(best_mask > 0.5)),
                        "low_confidence": True,
                    }
                )
                print(
                    f"    ⚠ Found with LOW confidence (score: {best_score:.3f}) -> Object ID {obj_id}"
                )
                obj_id += 1
            else:
                failed_objects.append({"prompt": prompt, "best_score": best_score})
                print(f"    ✗ Not found (best score: {best_score:.3f})")
        metadata = {
            "total_objects": obj_id - 1,
            "objects": segmented_objects,
            "failed": failed_objects,
        }
        return (combined_mask, metadata)


def scan_frames_for_objects(
    input_processor: InputProcessor,
    object_prompts: List[str],
    segmenter: SAM3Segmenter,
    num_frames_to_scan: int = 5,
    threshold: float = 0.3,
) -> Tuple[int, np.ndarray, Dict]:
    if input_processor.num_frames <= 1:
        frame_path = input_processor.get_frame_path(0) or str(
            input_processor.selected_frame_path
        )
        mask, metadata = segmenter.segment(frame_path, object_prompts, threshold)
        return (0, mask, metadata)
    frame_indices = []
    step = max(1, input_processor.num_frames // num_frames_to_scan)
    for i in range(0, input_processor.num_frames, step):
        frame_indices.append(i)
        if len(frame_indices) >= num_frames_to_scan:
            break
    print(f"\nScanning {len(frame_indices)} frames to find best segmentation...")
    print(f"  Frame indices: {frame_indices}")
    best_frame_idx = 0
    best_mask = None
    best_metadata = None
    best_score = -1
    for frame_idx in frame_indices:
        frame_path = input_processor.get_frame_path(frame_idx)
        if frame_path is None:
            continue
        print(f"\n  Frame {frame_idx}:")
        mask, metadata = segmenter.segment(
            frame_path,
            object_prompts,
            threshold,
            retry_with_variations=True,
            min_threshold=0.1,
        )
        num_found = metadata["total_objects"]
        avg_score = 0
        if metadata["objects"]:
            avg_score = sum((obj["score"] for obj in metadata["objects"])) / len(
                metadata["objects"]
            )
        low_conf_count = sum(
            (1 for obj in metadata["objects"] if obj.get("low_confidence", False))
        )
        frame_score = num_found * 10 + avg_score * 5 - low_conf_count * 2
        print(
            f"    Found {num_found}/{len(object_prompts)} objects, avg_score={avg_score:.3f}, frame_score={frame_score:.2f}"
        )
        if frame_score > best_score:
            best_score = frame_score
            best_frame_idx = frame_idx
            best_mask = mask
            best_metadata = metadata
        if num_found == len(object_prompts) and avg_score > 0.5:
            print(f"    ✓ Found all objects with good confidence, using this frame")
            break
    print(f"\n  Best frame: {best_frame_idx} (score: {best_score:.2f})")
    return (best_frame_idx, best_mask, best_metadata)
