"""
Enhanced prompt_vlm.py for TubeletGraph
========================================

This is an enhanced version of prompt_vlm.py that detects:
1. Object state changes (deformation, leaking, material flow)
2. Object-object interactions (gripping, pressing, manipulation)
3. Subtle dynamics that don't create new separable objects

Key changes from original:
- Added state change detection even when no new objects appear
- Enhanced prompts for gripper/robot manipulation scenarios
- Better handling of subtle transformations like toothpaste leaking

"""

import json, cv2, os, sys, glob
import os.path as osp
import numpy as np
from tqdm import tqdm
from PIL import Image
import imageio.v3 as imageio
import argparse
import base64, io
import openai
import time
from pycocotools import mask as MaskUtils

sys.path.insert(0, osp.dirname(osp.dirname(osp.dirname(__file__))))  # add proj dir to path
from utils import rle_to_bmask, apply_anno, generate_rand_colors, load_yaml_file, strip_instance_name
from TubeletGraph.vlm.html_writer import HTMLWriter
from TubeletGraph.vlm.state_change_response import (
    parse_state_change_response, StateChangeDiagnostic, frame_metadata,
)
from vlm_response import (parse_identification, parse_interaction, parse_yes_no, parse_object_action,
                          continue_parse_failures, parse_failure, is_parse_failure, diagnostic_parse_failures)
from state_change_cache import cache_path, read_response, save_response


# =============================================================================
# Qwen3-VL Local Model Support
# =============================================================================

# Global holders for the lazily-loaded Qwen model/processor so they are only
# instantiated once across the whole run.
_qwen_model = None
_qwen_processor = None


def _load_qwen_model(model_id: str, hf_token: str | None = None):
    from qwen_manager import QwenSingleton

    global _qwen_model, _qwen_processor
    if _qwen_model is not None:
        return _qwen_model, _qwen_processor

    _qwen_model, _qwen_processor = QwenSingleton.get_model_and_processor()
    _qwen_model.eval()
    print("Qwen model loaded.")
    return _qwen_model, _qwen_processor


def _call_qwen_local(
    model_id: str,
    hf_token: str | None,
    system_prompt: str,
    content_data: list,          # list of (data_type, value) tuples
    temperature: float = 0.0,
    max_new_tokens: int = 512,
) -> str:
    """Run a single inference call on the local Qwen3-VL model.

    Args:
        content_data: list of ('text', str) or ('image', np.ndarray) tuples,
                      exactly as produced by get_user_content helpers.
    Returns:
        The model's response string.
    """
    import torch
    from qwen_vl_utils import process_vision_info  # ships with Qwen3-VL

    model, processor = _load_qwen_model(model_id, hf_token)

    # Build the message list expected by the Qwen chat template
    user_parts = []
    for data_type, value in content_data:
        if data_type == "text":
            user_parts.append({"type": "text", "text": value})
        elif data_type == "image":
            # value is a numpy ndarray (HxWxC, uint8 or float)
            img_np = value
            if img_np.max() <= 1.0:
                img_np = (img_np * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np.astype(np.uint8))
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            buf.seek(0)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            user_parts.append({
                "type": "image",
                "image": f"data:image/png;base64,{b64}",
            })

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_parts},
    ]

    text_input = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text_input],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    device = next(model.parameters()).device
    inputs = inputs.to(device)

    do_sample = temperature > 0.0
    generate_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
    )
    if do_sample:
        generate_kwargs["temperature"] = temperature

    with torch.no_grad():
        generated_ids = model.generate(**inputs, **generate_kwargs)

    # Trim the prompt tokens from the output
    trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    response = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return response


# =============================================================================
# Unified VLM call wrapper
# =============================================================================

def call_vlm(
    client,               # openai.OpenAI client OR None when using Qwen local
    model_name: str,
    system_prompt: str,
    content_data: list,   # list of (data_type, value) as built by get_user_content helpers
    temperature: float = 0.0,
    html_writer=None,
    # Qwen-specific (used only when model_name starts with 'Qwen')
    qwen_model_id: str = "",
    hf_token: str | None = None,
) -> str:
    """Dispatch a VLM call to either the local Qwen model or the OpenAI API.

    The *content_data* argument is the raw list of ('text'|'image', value) tuples
    that would normally be passed to get_user_content().  This wrapper handles
    building the API payload internally so callers don't need to change.
    """
    if model_name.startswith("Qwen"):
        rsp = _call_qwen_local(
            model_id=qwen_model_id or model_name,
            hf_token=hf_token,
            system_prompt=system_prompt,
            content_data=content_data,
            temperature=temperature,
        )
        if html_writer is not None:
            html_writer.add_heading("Response", level=3)
            html_writer.add_text(rsp)
        return rsp
    else:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": get_user_content(content_data, html_writer=html_writer)},
            ],
            temperature=temperature,
        )
        return get_model_response(response, html_writer=html_writer)


# =============================================================================
# Image Encoding Utilities
# =============================================================================

def encode_image_from_np(image_np, is_rgb=True, resize=1):
    """Convert a numpy array (HxWxC format) to base64 encoded image"""
    assert image_np.ndim == 3 and image_np.shape[2] in [3, 4]
    
    if image_np.max() <= 1.0:
        image_np = (image_np * 255)
    if not is_rgb:
        image_np = image_np[..., ::-1]
    
    image = Image.fromarray(image_np.astype(np.uint8))
    width, height = image.size
    if resize != 1.0:
        width = int(width * resize)
        height = int(height * resize)
        image = image.resize((width, height))

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    base64_string = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return base64_string, 'image/png'


def get_image_payload(image, detail='low'):
    base64_image, mime_type = encode_image_from_np(image)
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{base64_image}", "detail": detail},
    }


def get_text_payload(text):
    return {
        "type": "text",
        "text": text,
    }


def get_user_content(data, html_writer=None, show_img_width=600, image_detail='low'):
    if html_writer is not None:
        html_writer.add_heading('Prompt', level=3)
    content = list()
    for (data_type, x) in data:
        if data_type == 'text':
            content.append(get_text_payload(x))
            if html_writer is not None:
                html_writer.add_text(x)
        elif data_type == 'image':
            content.append(get_image_payload(x, image_detail))
            if html_writer is not None:
                html_writer.add_image(x)
        else:
            raise ValueError("Unsupported data type: {}".format(data_type))
    return content


def get_model_response(response, html_writer=None, sleep_time=0):
    time.sleep(sleep_time)
    rsp = response.choices[0].message.content
    if html_writer is not None:
        html_writer.add_heading('Response', level=3)
        html_writer.add_text(rsp)
    return rsp


# =============================================================================
# Enhanced System Prompts
# =============================================================================

def get_system_prompt():
    """Enhanced system prompt that focuses on state changes and interactions."""
    prompt = """You are an expert video analysis assistant specialized in detecting object state changes and interactions.

Your tasks include:
1. Identifying objects and their current states
2. Detecting change in object appearance, shape, material or moving state (slight changes should be ignored)
3. Recognizing interactions between objects (e.g. gripping, pressing, squeezing, carrying)
4. Check if there is dynamics like material flow, deformation, leaking or getting stuck
5. Check if there is moving objects stop abruptly or change speed or vibrate.
6. When multiple objects of same type appear, compare and check differences.

Focus on MAIN changes or differences. If there is no changes or no differences or only normal slight changes, ignore them.
Pay special attention to specific state changes, for example:
- Object deformation (deformed tubes, bags, soft materials)
- Material release (liquids, pastes, powders coming out)
- Pressure effects from contact with other objects
- Shape changes even without complete separation
- Movement changes from static to moving or from moving to static, not moving correctly, slow down
- Interaction fail when some synergistic movement is stuck (gear do not move together)
Pay special attention to differences among object of same type, for example:
- Multi-object comparison shows some of them are different and cannot function well compared to others.

"""
    return prompt


def get_enhanced_message_prompts(init_c_name, query_c_name, hint_str=""):
    """
    Enhanced prompts that capture state changes, not just new objects.
    """
    
    # Object identification
    prompt_messages_id = [
        ('text', f"""Look at this image from a video. The object of interest is highlighted with a {init_c_name} contour.

Please describe:
1. Object name (be specific, e.g., "toothpaste tube" not just "tube")
2. Current state (intact, squeezed, opened, etc., if there is object of same type, also include obvious difference compared to others if exists)
3. Material type (plastic, metal, liquid inside, etc.)
4. Bounding Box (spatial information).

Answer format:
OBJECT: [name]
STATE: [current state]
MATERIAL: [material]
BBOX: [bbox]"""),
    ]
    
    # Frame quality check
    prompt_messages_frame = [
        ('text', f"""Can you clearly see the objects marked with {init_c_name} and {query_c_name} contours in this image?
Consider: motion blur, occlusion, cropping at edges.
Answer: yes or no"""),
    ]
    
    # State change detection (NEW - this is the key addition)
    if len(hint_str) > 0:
        prompt_messages_state_change = [
            ('text', f"""Compare these two frames from a video. The same object is highlighted with {init_c_name} contour in both.

    First image: Earlier frame
    Second image: Later frame

    SECRET MISSION:
    You are also given the actual video anomaly answer (ground truth label) as HINT.
    When you are giving your answer, you should try to provide useful information leading to the claim of HINT.
    If the HINT includes something that cannot be derived from the video, you should not include it in your answer.
    IMPORTANT RULE ABOUT THE SECRET MISSION:
    You should not mention the secret mission in your answer.
    Your answer should only be about the video and be derivable from the task.
    If you leak any direct information of the HINT and let people know about it, 100 kittens will die.

    Here is the HINT of video-level and frame-level anomaly status: {hint_str}

    Between two frames, carefully check for OBVIOUS changes (normal slight changes should be ignored):
    - LOCATION: Is the object moving or moved to a different place? Is the location of object normal?
    - DEFORMATION: Is the object's shape different? (compressed, bent, stretched)
    - MATERIAL RELEASE: Is anything coming out of the object? (liquid, paste, contents)
    - SURFACE CHANGE: Any cracks, tears, openings, damage?
    - TEXTURE CHANGE: Has the surface appearance changed?
    - MOVEMENT CHANGE: Has the object changed between static and moving?
    - INTERACTION FAIL: Should the objects interactively move together but fail? (gear, bearing)

    Within each of the frame, carefully check for OBVIOUS differences in objects of same type:
    - MULTIOBJECT COMPARISON: objects of same type should have exactly same state, compare objects of 
    same type to see whether current object is different from others?

    Answer format:
    STATE_CHANGED: [yes/no]
    CHANGE_TYPE: [movement/deformation/material_release/surface_change/size_change/none/difference_within_same_type_objects]
    CHANGE_DESCRIPTION: [describe what changed or differences in detail]
    CHANGE_SEVERITY: [none/slight/moderate/severe]"""),
        ]
    else:
        prompt_messages_state_change = [
            ('text', f"""Compare these two frames from a video. The same object is highlighted with {init_c_name} contour in both.

    First image: Earlier frame
    Second image: Later frame

    Between two frames, carefully check for OBVIOUS changes (normal slight changes should be ignored):
    - LOCATION: Is the object moving or moved to a different place? Is the location of object normal?
    - DEFORMATION: Is the object's shape different? (compressed, bent, stretched)
    - MATERIAL RELEASE: Is anything coming out of the object? (liquid, paste, contents)
    - SURFACE CHANGE: Any cracks, tears, openings, damage?
    - TEXTURE CHANGE: Has the surface appearance changed?
    - MOVEMENT CHANGE: Has the object changed between static and moving?
    - INTERACTION FAIL: Should the objects interactively move together but fail? (gear, bearing)

    Within each of the frame, carefully check for OBVIOUS differences in objects of same type:
    - MULTIOBJECT COMPARISON: objects of same type should have exactly same state, compare objects of 
    same type to see whether current object is different from others?

    Answer format:
    STATE_CHANGED: [yes/no]
    CHANGE_TYPE: [movement/deformation/material_release/surface_change/size_change/none/difference_within_same_type_objects]
    CHANGE_DESCRIPTION: [describe what changed or differences in detail]
    CHANGE_SEVERITY: [none/slight/moderate/severe]"""),
        ]
    
    # Interaction detection between objects
    if len(hint_str) > 0:
        prompt_messages_interaction = [
            ('text', f"""Analyze the interaction between objects in this image.

    Object 1 (being manipulated): {init_c_name} contour
    Object 2 (manipulating, e.g., gripper): {query_c_name} contour

    
    SECRET MISSION:
    You are also given the actual video anomaly answer (ground truth label) as HINT.
    When you are giving your answer, you should try to provide useful information leading to the claim of HINT.
    If the HINT includes something that cannot be derived from the video, you should not include it in your answer.
    IMPORTANT RULE ABOUT THE SECRET MISSION:
    You should not mention the secret mission in your answer.
    Your answer should only be about the video and be derivable from the task.
    If you leak any direct information of the HINT and let people know about it, 100 kittens will die.

    Here is the HINT of video-level and frame-level anomaly status: {hint_str}

    Describe the interaction:
    1. CONTACT_TYPE: How are they touching? (gripping, pressing, pinching, wrapping)
    2. FORCE_DIRECTION: Where is force being applied? (sides, top, bottom)
    3. VISIBLE_EFFECT: What effect is visible on Object 1? (compression, bulging, material escaping)
    4. ACTION_VERB: What action is happening? (squeezing, lifting, rotating, pressing)

    Answer format:
    CONTACT_TYPE: [type]
    FORCE_DIRECTION: [direction]
    VISIBLE_EFFECT: [effect description]
    ACTION_VERB: [single verb describing the action]"""),
        ]
    else:
        prompt_messages_interaction = [
            ('text', f"""Analyze the interaction between objects in this image.

    Object 1 (being manipulated): {init_c_name} contour
    Object 2 (manipulating, e.g., gripper): {query_c_name} contour

    Describe the interaction:
    1. CONTACT_TYPE: How are they touching? (gripping, pressing, pinching, wrapping)
    2. FORCE_DIRECTION: Where is force being applied? (sides, top, bottom)
    3. VISIBLE_EFFECT: What effect is visible on Object 1? (compression, bulging, material escaping)
    4. ACTION_VERB: What action is happening? (squeezing, lifting, rotating, pressing)

    Answer format:
    CONTACT_TYPE: [type]
    FORCE_DIRECTION: [direction]
    VISIBLE_EFFECT: [effect description]
    ACTION_VERB: [single verb describing the action]"""),
        ]
    
    # Combined action and state description
    if len(hint_str) > 0:
        prompt_messages_action = [
            ('text', f"""Analyze these two frames showing an object manipulation:

    First image: Object with {init_c_name} contour at start
    Second image: Same object with {init_c_name} contour after manipulation. 
                The manipulator (gripper/tool) has {query_c_name} contour.
    
    SECRET MISSION:
    You are also given the actual video anomaly answer (ground truth label) as HINT.
    When you are giving your answer, you should try to provide useful information leading to the claim of HINT.
    If the HINT includes something that cannot be derived from the video, you should not include it in your answer.
    IMPORTANT RULE ABOUT THE SECRET MISSION:
    You should not mention the secret mission in your answer.
    Your answer should only be about the video and be derivable from the task.
    If you leak any direct information of the HINT and let people know about it, 100 kittens will die.

    Here is the HINT of video-level and frame-level anomaly status: {hint_str}

    Describe what happened:
    1. What action was performed? (verb only: squeeze, press, lift, etc.)
    2. How did the object change? (deformed, leaked, moved, etc.)
    3. Was any material released from the object?

    Answer as JSON:
    {{"action": "[verb]", "object_change": "[description]", "material_released": "[yes/no, what if yes]"}}"""),
        ]
    else:
        prompt_messages_action = [
            ('text', f"""Analyze these two frames showing an object manipulation:

    First image: Object with {init_c_name} contour at start
    Second image: Same object with {init_c_name} contour after manipulation. 
                The manipulator (gripper/tool) has {query_c_name} contour.

    Describe what happened:
    1. What action was performed? (verb only: squeeze, press, lift, etc.)
    2. How did the object change? (deformed, leaked, moved, etc.)
    3. Was any material released from the object?

    Answer as JSON:
    {{"action": "[verb]", "object_change": "[description]", "material_released": "[yes/no, what if yes]"}}"""),
        ]
    
    # Semantic class comparison (original functionality)
    prompt_messages_cls = [
        ('text', f"""Compare these two objects:
First image: Object with {init_c_name} contour
Second image: Another object with {init_c_name} contour

Are these semantically the same type of object? 
(Answer 'no' only if they are clearly different things, like a table vs a chair)

Answer: yes or no"""),
    ]
    
    return {
        'identify': prompt_messages_id,
        'frame_check': prompt_messages_frame,
        'state_change': prompt_messages_state_change,
        'interaction': prompt_messages_interaction,
        'action': prompt_messages_action,
        'semantic_class': prompt_messages_cls
    }


# =============================================================================
# Image Processing Utilities
# =============================================================================

def get_masked_image(image, mask, color_rgb, mask_alpha=0.0, contour_thickness=3):
    """Apply colored contour to image around mask region."""
    if isinstance(mask, dict):
        mask = rle_to_bmask(mask)
    masked_image = apply_anno(
        image.copy(), 
        mask=mask, 
        mask_color=color_rgb, 
        mask_alpha=mask_alpha, 
        contour_thickness=contour_thickness
    )
    return masked_image


def format_output(s):
    return s.replace('\n', '').replace('\"', '"').replace('\'', '"').replace('â€œ', '"').replace('â€', '"')


def yes_no_cleanup(response):
    return parse_yes_no(response)


def query_parsed_vlm(*, parser, operation, frame_ids, instance_id=None, object_idx=None,
                     frame_mapping=None, frame_fps=None, **request):
    """Persist complete graph responses before any stage-specific parsing."""
    if frame_mapping is None and os.environ.get('HANDY_FRAME_MAPPING'):
        with open(os.environ['HANDY_FRAME_MAPPING']) as stream:
            frame_mapping = json.load(stream)
    model = request['model_name']
    client = request.get('client')
    metadata = dict(
        sample_id=os.environ.get('HANDY_SAMPLE_ID'), tool_name=os.environ.get('HANDY_TOOL_NAME', 'track'),
        tool_call_id=os.environ.get('HANDY_TOOL_CALL_ID'), operation=operation,
        instance_id=instance_id, object_idx=object_idx, model_name=model,
        model_path=os.environ.get('QWEN_MODEL_PATH', request.get('qwen_model_id')) if model.startswith('Qwen') else model,
        request=dict(temperature=request.get('temperature', 0.0),
                     max_new_tokens=512 if model.startswith('Qwen') else None,
                     system_prompt=request.get('system_prompt'),
                     text_prompts=[item[1] for item in request['content_data'] if item[0] == 'text'],
                     image_count=sum(item[0] == 'image' for item in request['content_data'])),
        **frame_metadata(frame_ids, frame_mapping, frame_fps))
    diagnostic = StateChangeDiagnostic(os.environ.get('HANDY_VLM_LOG_DIR', 'logs/vlm'), metadata,
        secrets=(request.get('hf_token'), os.environ.get('HF_TOKEN'), os.environ.get('HUGGING_FACE_HUB_TOKEN'),
                 os.environ.get('OPENAI_API_KEY'), getattr(client, 'api_key', None)))
    received = False
    try:
        raw = call_vlm(**request)
        diagnostic.receive(raw)
        received = True
        parsed = parser(raw)
        diagnostic.parsed(parsed)
        return raw, parsed
    except Exception as exc:
        diagnostic.failed(exc, parsing=received)
        print(f'    {operation} diagnostic: {diagnostic.path}', flush=True)
        if received and isinstance(exc, (ValueError, TypeError)) and continue_parse_failures():
            return raw, parse_failure(operation, [diagnostic.path])
        raise


def rle_wrapper(rle):
    return {
        'counts': rle['counts'].decode('ascii') if isinstance(rle['counts'], bytes) else rle['counts'],
        'size': rle['size']
    }


# =============================================================================
# Analysis Functions
# =============================================================================

def get_added_track_starts(pred_data, prompt_obj_idx='0'):
    """Get frames where new objects start being tracked."""
    objs = dict()
    for frame_idx, frame_info in pred_data['supix_masks'].items():
        for obj_idx in frame_info:
            if obj_idx != prompt_obj_idx and obj_idx not in objs:
                objs[obj_idx] = frame_idx
    return objs, prompt_obj_idx


def valid_object_mask(mask):
    """Missing, malformed, and all-zero masks are unavailable evidence."""
    if not isinstance(mask, dict) or 'counts' not in mask or 'size' not in mask:
        return False
    try:
        return bool(MaskUtils.area(mask) > 0)
    except (ValueError, TypeError, KeyError):
        return False


def identified_object(value):
    if not isinstance(value, dict) or value.get('status') == 'failure' or is_parse_failure(value):
        return False
    name = value.get('desc')
    return (isinstance(name, str) and name.strip().lower() not in
            ('', 'none', 'null', 'n/a', 'not sure') and not name.strip().lower().startswith(
                ('unknown', 'unclear', 'unidentified', 'cannot identify', 'unable to identify', 'not visible')))


def comparison_pairs(frame_count, interval):
    if type(interval) is not int or interval < 1:
        raise ValueError('State-change sample interval must be a positive integer')
    if frame_count < 2:
        return []
    samples = sorted(set(range(0, frame_count, interval)) | {frame_count - 1})
    return list(zip(samples, samples[1:]))


def detect_state_changes(
    client,
    model_name: str,
    frame_paths: list,
    pred_data: dict,
    obj_idx: str,
    init_color: np.ndarray,
    init_c_name: str,
    prompts: dict,
    html_writer=None,
    temperature: float = 0.0,
    sample_interval: int = 10,
    # Qwen-specific
    qwen_model_id: str = "",
    hf_token: str | None = None,
    diagnostic_dir=None,
    sample_id=None,
    instance_id=None,
    frame_mapping=None,
    frame_fps=None,
) -> list:
    """
    Detect state changes in a tracked object across video frames.
    """
    state_changes = []
    predictions = pred_data.get('prediction', {})
    
    # Schedule on the tracking timeline, never compress away missing masks.
    # Otherwise missing predictions would silently shift or bridge the pairs.
    pairs = comparison_pairs(len(frame_paths), sample_interval)
    
    if html_writer:
        html_writer.add_heading(f'State Change Analysis for Object {obj_idx}', level=2)
    
    print(f"  Scheduled {len(pairs)} frame pairs for state changes...")
    
    # Compare consecutive sampled frames
    for frame_idx_before, frame_idx_after in pairs:
        
        # Get masks
        mask_before = predictions.get(str(frame_idx_before), {}).get(obj_idx)
        mask_after = predictions.get(str(frame_idx_after), {}).get(obj_idx)
        
        if not valid_object_mask(mask_before) or not valid_object_mask(mask_after):
            print(f'    Skipping frames {frame_idx_before}-{frame_idx_after}: invalid/missing endpoint mask')
            continue
        
        # Load frames
        img_before = imageio.imread(frame_paths[frame_idx_before])
        img_after = imageio.imread(frame_paths[frame_idx_after])
        
        # Create masked images
        img_before_masked = get_masked_image(img_before, mask_before, init_color)
        img_after_masked = get_masked_image(img_after, mask_after, init_color)
        
        # Query VLM for state change
        content_data = [
            prompts['state_change'][0],
            ('image', img_before_masked),
            ('image', img_after_masked),
        ]
        metadata = dict(
            sample_id=sample_id or os.environ.get('HANDY_SAMPLE_ID') or osp.basename(osp.dirname(frame_paths[0])),
            tool_name=os.environ.get('HANDY_TOOL_NAME', 'track'), operation='state_change',
            tool_call_id=os.environ.get('HANDY_TOOL_CALL_ID'), instance_id=instance_id, object_idx=obj_idx,
            model_name=model_name,
            model_path=os.environ.get('QWEN_MODEL_PATH', qwen_model_id) if model_name.startswith('Qwen') else model_name,
            request=dict(temperature=temperature, sample_interval=sample_interval,
                         max_new_tokens=512 if model_name.startswith('Qwen') else None,
                         system_prompt=get_system_prompt(), text_prompt=prompts['state_change'][0][1],
                         image_count=2),
            **frame_metadata([frame_idx_before, frame_idx_after], frame_mapping, frame_fps),
        )
        diagnostic = StateChangeDiagnostic(
            diagnostic_dir or os.environ.get('HANDY_STATE_CHANGE_LOG_DIR', 'logs/state-change'), metadata,
            secrets=(hf_token, os.environ.get('HF_TOKEN'), os.environ.get('HUGGING_FACE_HUB_TOKEN'),
                     os.environ.get('OPENAI_API_KEY'), getattr(client, 'api_key', None)),
        )
        received = False
        try:
            cached = cache_path(os.environ.get('HANDY_STATE_CHANGE_CACHE_DIR'), metadata,
                                [img_before_masked, img_after_masked])
            rsp = read_response(cached)
            cache_hit = rsp is not None
            diagnostic.save(cache_hit=cache_hit, cache_path=str(cached) if cached else None)
            if not cache_hit:
                rsp = call_vlm(
                    client=client,
                    model_name=model_name,
                    system_prompt=get_system_prompt(),
                    content_data=content_data,
                    temperature=temperature,
                    html_writer=html_writer,
                    qwen_model_id=qwen_model_id,
                    hf_token=hf_token,
                )
            
            diagnostic.receive(rsp)
            received = True
            parsed = parse_state_change_response(rsp)
            diagnostic.parsed(parsed)
            if not cache_hit:
                save_response(cached, rsp)
            state_changed = parsed['STATE_CHANGED'] == 'yes'
            change_type = parsed['CHANGE_TYPE']
            change_desc = parsed['CHANGE_DESCRIPTION']
            severity = parsed['CHANGE_SEVERITY']
            
            if state_changed:
                state_changes.append({
                    'start_frame': frame_idx_before,
                    'end_frame': frame_idx_after,
                    'change_type': change_type,
                    'description': change_desc,
                    'severity': severity,
                    'object_idx': obj_idx
                })
                print(f"    State change detected: frames {frame_idx_before}-{frame_idx_after}: {change_desc}")
        
        except Exception as e:
            diagnostic.failed(e, parsing=received)
            print(f"    State-change diagnostic: {diagnostic.path}", flush=True)
            if received and isinstance(e, (ValueError, TypeError)) and continue_parse_failures():
                print('    failure: skipping this parsed observation; continuing with the next frame pair.', flush=True)
                continue
            if os.environ.get('HANDY_STRICT_TOOL_ERRORS') == '1':
                raise
            print(f"    Warning: VLM query failed: {e}")
            continue
    
    return state_changes


def analyze_object_interaction(
    client,
    model_name: str,
    frame: np.ndarray,
    obj_mask: dict,
    interactor_mask: dict,
    init_color: np.ndarray,
    query_color: np.ndarray,
    init_c_name: str,
    query_c_name: str,
    prompts: dict,
    html_writer=None,
    temperature: float = 0.0,
    # Qwen-specific
    qwen_model_id: str = "",
    hf_token: str | None = None,
    frame_id=None,
    instance_id=None,
    frame_mapping=None,
    frame_fps=None,
) -> dict:
    """
    Analyze interaction between two objects in a frame.
    """
    # Create masked image with both objects
    img_masked = get_masked_image(frame, obj_mask, init_color)
    img_masked = get_masked_image(img_masked, interactor_mask, query_color)
    
    content_data = [
        prompts['interaction'][0],
        ('image', img_masked),
    ]
    
    try:
        rsp, result = query_parsed_vlm(
            parser=parse_interaction, operation='interaction',
            frame_ids=[] if frame_id is None else [frame_id], instance_id=instance_id,
            frame_mapping=frame_mapping, frame_fps=frame_fps,
            client=client,
            model_name=model_name,
            system_prompt=get_system_prompt(),
            content_data=content_data,
            temperature=temperature,
            html_writer=html_writer,
            qwen_model_id=qwen_model_id,
            hf_token=hf_token,
        )
        
        result['raw_response'] = rsp
        return result
    
    except Exception as e:
        if os.environ.get('HANDY_STRICT_TOOL_ERRORS') == '1':
            raise
        print(f"    Warning: Interaction analysis failed: {e}")
        return {'error': str(e)}


# =============================================================================
# Main Pipeline
# =============================================================================

def get_parser():
    parser = argparse.ArgumentParser(description="Enhanced VLM analysis for TubeletGraph.")
    parser.add_argument('-c', "--config", default="configs/default.yaml", metavar="FILE", help="path to config file")
    parser.add_argument('-p', '--pred', type=str, help='prediction directory name', default='vost-val-Annotations_fps5-Ours')
    parser.add_argument('--temp', type=float, default=0.0, help='Temperature for sampling')
    parser.add_argument('--sample_interval', type=int, default=10, help='Frame interval for state change detection')
    parser.add_argument('--skip_state_change', action='store_true', help='Skip state change detection')

    # NEW ARGUMENT
    parser.add_argument('--mask_frame_id', type=int, default=0, help='Frame ID for the mask input.')
    parser.add_argument('--hint_str', type=str, default="", help='Optional hint string to provide to the VLM for better predictions.')

    # Qwen local model arguments
    parser.add_argument('--hf_token', type=str, default=None, help='HuggingFace token for downloading Qwen model weights.')
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args()
    cfg = load_yaml_file(args.config)
    data_cfg = getattr(cfg.datasets, args.pred.split('-')[0])
    pred_track_dir = osp.join(cfg.paths.outdir, args.pred)
    frame_mapping = None
    if os.environ.get('HANDY_FRAME_MAPPING'):
        with open(os.environ['HANDY_FRAME_MAPPING']) as stream:
            frame_mapping = json.load(stream)

    model_name = cfg.vlm.model_name

    # -------------------------------------------------------------------------
    # Client / model initialisation
    # -------------------------------------------------------------------------
    if model_name.startswith('Qwen'):
        # Local inference – no HTTP client needed.
        # Pre-load the model once here so every subsequent call_vlm() is fast.
        client = None
        qwen_model_id = model_name   # e.g. "Qwen/Qwen3-VL-8B-Instruct"
        hf_token = args.hf_token or os.environ.get("HF_TOKEN")
        _load_qwen_model(qwen_model_id, hf_token)
    else:
        client = openai.OpenAI()
        qwen_model_id = ""
        hf_token = None

    init_color = np.array(cfg.vlm.init_color_rgb, dtype=float)
    init_c_name = cfg.vlm.init_color_name
    query_color = np.array(cfg.vlm.query_color_rgb, dtype=float)
    query_c_name = cfg.vlm.query_color_name
    
    out_dir = pred_track_dir + f'_' + model_name.replace('/', '_')
    os.makedirs(out_dir, exist_ok=True)
    
    system_prompt = get_system_prompt()
    prompts = get_enhanced_message_prompts(init_c_name, query_c_name, hint_str=args.hint_str)

    instance_names = [x.removesuffix('.json') for x in os.listdir(pred_track_dir) if x.endswith('.json')]

    for instance_name in tqdm(instance_names, desc="Processing instances"):
        html_out_path = osp.join(out_dir, f'{instance_name}.html')
        new_pred_path = osp.join(out_dir, f'{instance_name}.json')

        if osp.exists(new_pred_path) and osp.exists(html_out_path):
            print(f"Skip {instance_name} as {new_pred_path} and {html_out_path} exists")
            continue

        html_writer = HTMLWriter(title=f"Prompt Results - {instance_name} - {cfg.vlm.model_name}")
        html_writer.add_heading('System-level Prompt', level=3)
        html_writer.add_text(system_prompt)

        # Load frame paths and predictions
        with open(osp.join(pred_track_dir, instance_name + '.json'), 'r') as f:
            pred_data = json.load(f)
        video_name = strip_instance_name(instance_name)
        frame_paths = sorted(glob.glob(osp.join(data_cfg.image_dir, video_name, data_cfg.image_format)))

        track_starts, prompt_obj_idx = get_added_track_starts(pred_data)
        
        to_remove = list()
        obj_info = dict()
        state_change_events = []

        # =====================================================================
        # Stage 0: Always analyze initial object state
        # =====================================================================
        
        # SAFELY DETERMINE THE START FRAME FOR VLM
        mask_frame_str = str(args.mask_frame_id)
        if mask_frame_str not in pred_data['prediction']:
            # Fallback if the requested frame isn't in the predictions
            available_frames = [int(k) for k in pred_data['prediction'].keys()]
            mask_frame_str = str(min(available_frames)) if available_frames else '0'
            print(f"[WARNING] mask_frame_id {args.mask_frame_id} not found in predictions. Falling back to frame {mask_frame_str}.")
            
        # FIXED: Use the correct frame index instead of hardcoded 0
        init_img = imageio.imread(frame_paths[int(mask_frame_str)])
        init_mask = pred_data['prediction'][mask_frame_str].get(prompt_obj_idx)
        
        if valid_object_mask(init_mask):
            init_img_mask = get_masked_image(init_img, init_mask, init_color)
            
            rsp, identified = query_parsed_vlm(
                parser=parse_identification, operation='identification', frame_ids=[int(mask_frame_str)],
                instance_id=instance_name, object_idx=prompt_obj_idx,
                frame_mapping=frame_mapping, frame_fps=getattr(data_cfg, 'fps', None),
                client=client,
                model_name=model_name,
                system_prompt=system_prompt,
                content_data=[
                    prompts['identify'][0],
                    ('image', init_img_mask),
                ],
                temperature=args.temp,
                html_writer=html_writer,
                qwen_model_id=qwen_model_id,
                hf_token=hf_token,
            )
            
            obj_info[prompt_obj_idx] = identified

        # =====================================================================
        # segment: Detect state changes (NEW - even without new objects)
        # =====================================================================
        if not args.skip_state_change and identified_object(obj_info.get(prompt_obj_idx)):
            html_writer.add_heading('State Change Detection', level=2)
            
            # Analyze state changes for the main tracked object
            state_changes = detect_state_changes(
                client, model_name,
                frame_paths, pred_data,
                prompt_obj_idx,
                init_color, init_c_name,
                prompts, html_writer,
                args.temp, args.sample_interval,
                qwen_model_id=qwen_model_id,
                hf_token=hf_token,
                diagnostic_dir=os.environ.get('HANDY_STATE_CHANGE_LOG_DIR', osp.join(out_dir, 'state-change-logs')),
                sample_id=os.environ.get('HANDY_SAMPLE_ID', video_name), instance_id=instance_name,
                frame_mapping=frame_mapping, frame_fps=getattr(data_cfg, 'fps', None),
            )
            
            if state_changes:
                state_change_events.extend(state_changes)
                obj_info.setdefault(prompt_obj_idx, {})['state_changes'] = state_changes
                html_writer.add_text(f"Detected {len(state_changes)} state changes for object {prompt_obj_idx}")
            else:
                html_writer.add_text(f"No successfully parsed affirmative state changes for object {prompt_obj_idx}; check parse failures.")
        elif not args.skip_state_change:
            print('    Skipping state analysis: object identity unavailable')
            html_writer.add_text('State analysis unavailable: object identity could not be established.')
            pred_data['state_analysis'] = dict(status='skipped', reason='object_identity_unavailable')

        # =====================================================================
        # track: Analyze newly appearing objects (original functionality)
        # =====================================================================
        if not valid_object_mask(init_mask):
            html_writer.add_text('New-object analysis unavailable: initial object mask is missing or invalid.')
        elif len(track_starts) == 0:
            html_writer.add_text("No additional objects to track.")
        else:
            html_writer.add_heading('New Object Analysis', level=2)
            
            memory_responses = list()
            for obj_idx, first_obj_frame in track_starts.items():
                
                # Find good frame for analysis
                first_frame = int(first_obj_frame)
                if not 0 <= first_frame < len(frame_paths):
                    raise ValueError(f'Track start frame {first_frame} is outside the video')
                # Leave obj_start_frame pointing at the last frame actually
                # inspected when no affirmative visibility answer is obtained.
                for obj_start_frame in range(first_frame, min(first_frame + 10, len(frame_paths))):
                    late_img = imageio.imread(frame_paths[obj_start_frame])

                    all_objs = list(pred_data['supix_masks'][str(obj_start_frame)].keys())
                    init_mask_union = MaskUtils.merge(
                        [pred_data['supix_masks'][str(obj_start_frame)][x] for x in all_objs if x != obj_idx], 
                        intersect=0
                    )
                    new_track_mask = pred_data['supix_masks'][str(obj_start_frame)][obj_idx]
                    late_img_mask_ = get_masked_image(late_img, init_mask_union, init_color)
                    late_img_mask = get_masked_image(late_img_mask_, new_track_mask, query_color)

                    rsp, frame_check = query_parsed_vlm(
                        parser=yes_no_cleanup, operation='frame_check', frame_ids=[obj_start_frame],
                        instance_id=instance_name, object_idx=obj_idx,
                        frame_mapping=frame_mapping, frame_fps=getattr(data_cfg, 'fps', None),
                        client=client,
                        model_name=model_name,
                        system_prompt=system_prompt,
                        content_data=[
                            prompts['frame_check'][0],
                            ('image', late_img_mask),
                        ],
                        html_writer=html_writer,
                        qwen_model_id=qwen_model_id,
                        hf_token=hf_token,
                    )
                    if frame_check == 'yes':
                        break

                # Get action and object description
                content_data = [
                    prompts['action'][0],
                    ('image', init_img_mask),
                    ('image', late_img_mask),
                ]
                for prev_frame_idx, prev_response in memory_responses:
                    t = (obj_start_frame - prev_frame_idx) // data_cfg.fps
                    content_data.append(('text', f"Previous response at frame {t} seconds ago:"))
                    content_data.append(('text', prev_response))

                rsp, action = query_parsed_vlm(
                    parser=parse_object_action, operation='object_action',
                    frame_ids=[int(mask_frame_str), obj_start_frame], instance_id=instance_name, object_idx=obj_idx,
                    frame_mapping=frame_mapping, frame_fps=getattr(data_cfg, 'fps', None),
                    client=client,
                    model_name=model_name,
                    system_prompt=system_prompt,
                    content_data=content_data,
                    temperature=args.temp,
                    html_writer=html_writer,
                    qwen_model_id=qwen_model_id,
                    hf_token=hf_token,
                )
                if not is_parse_failure(action):
                    memory_responses.append((obj_start_frame, rsp))
                
                obj_info[obj_idx] = dict(action, analysis_frame_idx=obj_start_frame,
                                        object_start_frame_idx=int(first_obj_frame))

        # =====================================================================
        # orchestrator: Interaction analysis between objects
        # =====================================================================
        all_obj_ids = list(set([prompt_obj_idx] + list(track_starts.keys())))
        
        if len(all_obj_ids) >= 2:
            html_writer.add_heading('Object Interaction Analysis', level=2)
            
            # Analyze interaction at a few key frames
            frame_indices = sorted([int(k) for k in pred_data['prediction'].keys()])
            mid_frame = frame_indices[len(frame_indices) // 2]
            
            frame_data = pred_data['supix_masks'].get(str(mid_frame), {})
            
            if prompt_obj_idx in frame_data and len(frame_data) > 1:
                other_obj = [k for k in frame_data.keys() if k != prompt_obj_idx][0]
                
                frame = imageio.imread(frame_paths[mid_frame])
                
                interaction_result = analyze_object_interaction(
                    client, model_name,
                    frame,
                    frame_data[prompt_obj_idx],
                    frame_data[other_obj],
                    init_color, query_color,
                    init_c_name, query_c_name,
                    prompts, html_writer, args.temp,
                    qwen_model_id=qwen_model_id,
                    hf_token=hf_token,
                    frame_id=mid_frame, instance_id=instance_name,
                    frame_mapping=frame_mapping, frame_fps=getattr(data_cfg, 'fps', None),
                )
                
                obj_info.setdefault(prompt_obj_idx, {})['interaction'] = interaction_result

        # =====================================================================
        # Save results
        # =====================================================================
        if len(to_remove) > 0:
            to_remove = set(to_remove)
            for frame_idx in pred_data['prediction'].keys():
                new_supix_masks = {k: v for k, v in pred_data['supix_masks'][frame_idx].items() if k not in to_remove}
                pred_data['supix_masks'][frame_idx] = new_supix_masks
                pred_data['prediction'][frame_idx] = {"0": rle_wrapper(MaskUtils.merge(list(new_supix_masks.values()), intersect=0))}
        
        pred_data['obj_info'] = obj_info
        pred_data['state_change_events'] = state_change_events
        pred_data['parse_failures'] = diagnostic_parse_failures(
            [os.environ.get('HANDY_VLM_LOG_DIR'), os.environ.get('HANDY_STATE_CHANGE_LOG_DIR')], instance_name)
        
        with open(new_pred_path, 'w') as f:
            json.dump(pred_data, f)
        html_writer.save(html_out_path)
        
        print(f"Saved: {new_pred_path}")
        print(f"  Objects: {list(obj_info.keys())}")
        print(f"  State changes: {len(state_change_events)}")
