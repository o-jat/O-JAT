import os
import re
from pathlib import Path
from typing import List, Tuple, Optional

NARRATION_MAX_FRAMES = 8


def _select_narrate_frames(
    frames_dir: str, max_frames: int = NARRATION_MAX_FRAMES
) -> List[str]:
    exts = {".jpg", ".jpeg", ".png"}
    all_frames = sorted(
        (str(f) for f in Path(frames_dir).iterdir() if f.suffix.lower() in exts)
    )
    if not all_frames:
        return []
    if len(all_frames) <= max_frames:
        return all_frames
    step = (len(all_frames) - 1) / (max_frames - 1)
    return [all_frames[round(i * step)] for i in range(max_frames)]


def generate_narration_and_fps(
    frames_dir: str, objects: List[str], vlm_model: str = "qwen", verbose: bool = False
) -> Tuple[str, Optional[int]]:
    if vlm_model != "qwen":
        raise ValueError("Only the local Qwen tool model is supported")
    frame_paths = _select_narrate_frames(frames_dir, max_frames=NARRATION_MAX_FRAMES)
    if not frame_paths:
        if verbose:
            print("  [Narration] No frames found in frames_dir — skipping.")
        return ("", None)
    objects_str = (
        ", ".join((str(o) for o in objects)) if objects else "the objects in the scene"
    )
    system_prompt = "You are an expert video analyst specialising in physical anomaly detection. You receive a sequence of frames sampled uniformly from a video and a list of detected objects. Your job is to describe the video content with temporal precision and to recommend an appropriate processing frame rate."
    user_prompt = f"I am providing {len(frame_paths)} evenly-spaced frames from a video sequence.\nThe following objects have been detected in the scene: {objects_str}.\n\nPlease provide TWO things:\n\n1. A detailed TEMPORAL NARRATION describing what happens across these frames.\n   Requirements:\n   - Use description tune (firstly, then, after that, ...) and do NOT use detailed frame id.\n   - Focus on the detected objects and how they interact or change state over time.\n   - Name EACH object in your narration with appearance features like color and shape.\n   - For EACH object, explicitly state at every temporal stage whether it is\n     MOVING or STATIC, e.g. 'Object A continues to move forward, but Object B\n     stops moving and remains still from this point onward.'\n   - Describe any deformation, contact, separation, acceleration, or other\n     physical state changes in chronological order.\n   - Reference approximate frame ranges where relevant.\n\n2. A recommended FPS (frames per second) integer for video graph construction. Default 3.\n   - Range: integer between 2 and 10 (inclusive).\n   - Use a HIGHER value (e.g. 5–10) for fast-moving or highly dynamic scenes.\n   - Use a LOWER value (e.g. 2–5) for slow, static, or gradually changing scenes.\n   - Choose the value that best captures the temporal density of meaningful\n     state changes without redundant frames.\n\nRespond using EXACTLY this format (no text outside the tags):\n\n<NARRATION>\n[Your detailed temporal narration here]\n</NARRATION>\n<FPS>\n[Integer between 2 and 10]\n</FPS>"
    raw_response = ""
    try:
        if verbose:
            print(
                f"  [Narration] Querying Qwen via Singleton Manager with {len(frame_paths)} frame(s) for narrate + FPS …"
            )
        import torch
        from tool_space.model import ToolModel

        model, processor = ToolModel.get_model_and_processor()
        messages = []
        if system_prompt:
            messages.append(
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
            )
        user_content = []
        for p in frame_paths:
            abs_path = os.path.abspath(p)
            user_content.append({"type": "image", "url": abs_path})
        user_content.append({"type": "text", "text": user_prompt})
        messages.append({"role": "user", "content": user_content})
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = model.device
        inputs = {
            k: v.to(device) if hasattr(v, "to") else v for (k, v) in inputs.items()
        }
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs, max_new_tokens=1024, temperature=0.0, do_sample=False
            )
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for (in_ids, out_ids) in zip(inputs["input_ids"], generated_ids)
        ]
        raw_response = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
    except Exception as e:
        if verbose:
            print(f"  [Narration] {vlm_model.upper()} call failed: {e}")
        return ("", None)
    narrate_match = re.search("<NARRATION>(.*?)</NARRATION>", raw_response, re.DOTALL)
    narrate = narrate_match.group(1).strip() if narrate_match else ""
    fps_match = re.search("<FPS>\\s*(\\d+)\\s*</FPS>", raw_response)
    if fps_match:
        fps_raw = int(fps_match.group(1))
        dynamic_fps: Optional[int] = max(2, min(10, fps_raw))
    else:
        dynamic_fps = None
    if verbose:
        fps_display = (
            str(dynamic_fps) if dynamic_fps is not None else "N/A (will use --fps)"
        )
        print(f"  [Narration] Recommended FPS: {fps_display}")
        if narrate:
            preview = narrate[:140].replace("\n", " ")
            print(f"  [Narration] '{preview}{('…' if len(narrate) > 140 else '')}'")
        else:
            print("  [Narration] WARNING: <NARRATION> tag missing in VLM response.")
            print(
                f"  [Narration] Raw response (first 400 chars):\n{raw_response[:400]}"
            )
    return (narrate, dynamic_fps)
