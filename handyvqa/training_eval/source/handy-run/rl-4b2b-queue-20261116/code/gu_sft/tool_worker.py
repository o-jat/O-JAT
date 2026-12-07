"""Concrete recognition, local narration, and TubeletGraph tracking tools."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .rollout import atomic_json, parse_action
from .partial_state import parse_specialist_response
from TubeletGraph.vlm_response import (parse_json_response, parse_state_response, ResponseFormatError,
                                      continue_parse_failures, parse_failure, is_parse_failure)


def sampled_indices(count, source_fps, target_fps, anchor):
    if count < 1 or not math.isfinite(source_fps) or source_fps <= 0 or not 0 <= anchor < count:
        raise ValueError('Invalid video timing/segmentation anchor')
    n = max(1, math.ceil(count / source_fps * target_fps))
    return sorted({min(count - 1, round(i * source_fps / target_fps)) for i in range(n)} | {anchor})


def stride_indices(count, stride, anchor):
    """Keep the source-frame grid, the exact mask anchor, and the final frame."""
    if (type(stride) is not int or stride < 1 or count < 1
            or not 0 <= anchor < count):
        raise ValueError('Invalid source-frame stride/segmentation anchor')
    return sorted(set(range(0, count, stride)) | {anchor, count - 1})


def target_grounding_prompt(question, inventory):
    return ('Inspect the sampled video frames and select only visible objects needed to answer the question. '
            'Include relevant hands, manipulated objects, tools, and reference objects needed '
            'for spatial or comparative reasoning. Omit unrelated background items. '
            'Question/options guide attention; they are not evidence that an object exists. '
            'Do not choose an answer or invent objects mentioned only in the options. '
            'The inventory is a fallible first-frame recognition result: verify each selected '
            'target against the visible frames. Select from this inventory by its zero-based '
            'index; do not invent indices, rename targets, or select duplicate entries. '
            'Use the smallest sufficient set for answering the question, retaining reference '
            'objects when needed. Return ONLY a JSON object with exactly these fields: '
            '{"scene_description":"Brief visible scene", "selected_objects":'
            '[{"inventory_index":0,"reason":"Why this visible entity is needed"}]}. '
            'Return selected_objects=[] if no listed target is visibly relevant.\n'
            + json.dumps(dict(question=question, inventory=[dict(inventory_index=i, description=obj)
                         for i, obj in enumerate(inventory)]), ensure_ascii=False))


def validate_target_grounding(value, inventory):
    if (not isinstance(value, dict) or set(value) != {'scene_description', 'selected_objects'}
            or not isinstance(value['scene_description'], str) or not value['scene_description'].strip()
            or not isinstance(value['selected_objects'], list)):
        raise ValueError('Grounding requires a scene_description and selected_objects list')
    seen = set()
    for target in value['selected_objects']:
        if not isinstance(target, dict) or set(target) != {'inventory_index', 'reason'}:
            raise ValueError('Each grounding target requires inventory_index and reason')
        index = target['inventory_index']
        if type(index) is not int or not 0 <= index < len(inventory) or index in seen:
            raise ValueError('Grounding indices must be unique integers from the recognized inventory')
        if not isinstance(target['reason'], str) or not target['reason'].strip():
            raise ValueError('Each grounding target needs a nonempty visible-evidence reason')
        seen.add(index)


def decode_video(filename, destination):
    import cv2
    destination.mkdir()
    cap = cv2.VideoCapture(filename)
    count = 0
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {filename}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Video has invalid FPS')
        expected = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Both VAD's frame scanner and SAM2 require numbered JPEG frames.
            if not cv2.imwrite(str(destination / f'{count:07d}.jpg'), frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise ValueError('Could not save decoded frame')
            count += 1
        if count < 1 or (expected > 0 and count != expected):
            raise ValueError(f'Incomplete video decode: {count}/{expected}')
    finally:
        cap.release()
    return dict(frames=str(destination), frame_count=count, source_fps=fps)


def _generate_local(messages, max_new_tokens=2048):
    import torch
    from qwen_manager import QwenSingleton
    from qwen_vl_utils import process_vision_info
    model, processor = QwenSingleton.get_model_and_processor()
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    imgs, videos = process_vision_info(messages)
    inputs = processor(text=[text], images=imgs, videos=videos, padding=True,
                       truncation=False, return_tensors='pt').to(model.device)
    capacity = getattr(getattr(model.config, 'text_config', model.config), 'max_position_embeddings', None)
    if capacity and inputs['input_ids'].shape[1] + max_new_tokens > capacity:
        raise ValueError('Tool evidence exceeds model context; refusing truncation')
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    raw = processor.batch_decode(output[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True,
                                 clean_up_tokenization_spaces=False)[0]
    generated = output.shape[1] - inputs['input_ids'].shape[1]
    image_count = len(imgs) if imgs is not None else 0
    return raw, dict(input_tokens=inputs['input_ids'].shape[1], generated_tokens=generated,
                     image_count=image_count, has_pixel_values='pixel_values' in inputs,
                     model_path=os.environ['QWEN_MODEL_PATH'],
                     token_limit_reached=generated >= max_new_tokens)


def local_query(prompt, images=(), *, validate, audit_path, max_attempts=2,
                protocol='json', system=None, max_new_tokens=2048, required_image_count=None,
                max_retry_tokens=None, failure_operation=None, accept_truncated_state=False):
    """Retry malformed model output only; retain original evidence and diagnostics."""
    from PIL import Image
    if max_attempts < 1:
        raise ValueError('max_attempts must be positive')
    max_attempts = min(max_attempts, 2)  # One corrective retry, never a repeated third generation.
    if max_retry_tokens is None:
        max_retry_tokens = max_new_tokens
    if (type(max_new_tokens) is not int or type(max_retry_tokens) is not int
            or not 0 < max_new_tokens <= max_retry_tokens):
        raise ValueError('Token budgets must be positive integers with max_retry_tokens >= max_new_tokens')
    if protocol not in ('json', 'state'):
        raise ValueError('Unsupported tool output protocol')
    if protocol == 'state':
        required_image_count = 8
    if required_image_count is not None and len(images) != required_image_count:
        raise ValueError(f'Tool requires {required_image_count} visual frames')
    visual = []
    for path in images:
        with Image.open(path) as source:
            image = source.convert('RGB')
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        visual.append({'type': 'image', 'image': image})
    original = {'role': 'user', 'content': visual + [{'type': 'text', 'text': prompt}]}
    prefix = [{'role': 'system', 'content': system}] if system else []
    messages = prefix + [original]
    print('TRACKING_FORMAT_HOTFIX=restore-tracking-format-20261115T064500Z', flush=True)
    audit = dict(hotfix_version='restore-tracking-format-20261115T064500Z', restored_from='tracking-format-20261114T184917Z', max_attempts=max_attempts, prompt=prompt, system=system, protocol=protocol, max_new_tokens=max_new_tokens,
                 max_retry_tokens=max_retry_tokens,
                 required_image_count=required_image_count,
                 images=[str(path) for path in images], attempts=[], passed=False)
    atomic_json(audit_path, audit)
    token_budget = max_new_tokens
    for attempt in range(max_attempts):
        # Runtime/CUDA errors and deadlines must propagate, not become JSON retries.
        raw, metadata = _generate_local(messages, max_new_tokens=token_budget)
        record = dict(attempt=attempt + 1, raw=raw, **metadata)
        record['max_new_tokens'] = token_budget
        audit['attempts'].append(record)
        atomic_json(audit_path, audit)  # Keep raw output even if validation fails.
        if required_image_count is not None and (metadata.get('image_count') != required_image_count
                                                 or not metadata.get('has_pixel_values')):
            raise RuntimeError('Required visual inputs were not passed to the model processor')
        try:
            if protocol == 'state' and accept_truncated_state:
                value = parse_specialist_response(raw, token_limit_reached=metadata.get('token_limit_reached', False))
            else:
                value = parse_state_response(raw) if protocol == 'state' else parse_json_response(raw)
            validate(value)
        except ValueError as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
            record['status'] = 'failure'
            atomic_json(audit_path, audit)
            print(f'JSON response attempt {attempt + 1}/{max_attempts} failed: {exc}; audit: {audit_path}',
                  flush=True)
            repeated = any(previous.get('raw') == raw for previous in audit['attempts'][:-1])
            record['repeated_output'] = repeated
            if attempt + 1 == max_attempts or repeated:
                if continue_parse_failures():
                    failure = parse_failure(failure_operation or (
                        'native_state' if protocol == 'state' else 'structured_response'), [audit_path])
                    audit.update(status='failure', failure=failure)
                    atomic_json(audit_path, audit)
                    return failure
                raise ResponseFormatError(f'Tool model returned invalid JSON/schema after {max_attempts} attempts; '
                                 f'last error: {exc}; audit: {audit_path}') from exc
            required = ('<state>{"state_changes": [...]}</state>' if protocol == 'state'
                        else 'one complete JSON object matching the requested schema')
            feedback = ('Your response failed validation: ' + str(exc) + '. Return ' + required + '. '
                        'Use double-quoted keys, colons, and properly escaped strings. Be concise. '
                        'Use only the original evidence, preserve uncertainty, and do not choose an answer.')
            if protocol == 'state':
                feedback += (' Use at most 8 events, each with exactly object and change string fields. '
                             'Keep object under 120 characters and change under 3000 characters. '
                             'Summarize repeated transitions instead of enumerating frame pairs.')
            if metadata.get('token_limit_reached'):
                # A cut-off answer is not usable conversation history: replaying it
                # can anchor the next greedy generation to the same repetitive list.
                # Regenerate from all original pixels/text; never repair partial JSON.
                token_budget = min(token_budget * 2, max_retry_tokens)
                feedback += (' The previous response exhausted its output token budget. '
                             'Start again with a compact complete response; merge repeated descriptions '
                             'of the same event, avoid enumerating unchanged frame pairs, '
                             'and close every JSON container and output tag.')
                revised = dict(original, content=original['content'] + [{'type': 'text', 'text': feedback}])
                messages = prefix + [revised]
            else:
                # Keep only the last rejected answer for ordinary format corrections.
                messages = prefix + [original, {'role': 'assistant', 'content': raw},
                            {'role': 'user', 'content': feedback}]
        else:
            record['valid'] = True
            audit['passed'] = True
            if isinstance(value, dict) and value.get('truncated'):
                record['truncated'] = True
                audit['evidence_complete'] = False
            atomic_json(audit_path, audit)
            return value


def track_frame_indices(count):
    """Eight evenly spaced frames; repeat available frames for a short clip."""
    if count < 1:
        raise ValueError('track needs a nonempty video')
    return [round(i * (count - 1) / 7) for i in range(8)]


def validate_state(value):
    if not isinstance(value, dict) or not isinstance(value.get('state_changes'), list):
        raise ValueError('track requires a state_changes list')
    for event in value['state_changes']:
        if not isinstance(event, dict) or not event:
            raise ValueError('Each state change must be a nonempty object')


def validate_bounded_state(value):
    validate_state(value)
    if set(value) != {'state_changes'} or len(value['state_changes']) > 8:
        raise ValueError('Return only state_changes, with at most 8 concise events')
    for event in value['state_changes']:
        if set(event) != {'object', 'change'}:
            raise ValueError('Each event requires exactly object and change')
        for key, limit in [('object', 120), ('change', 3000)]:
            if not isinstance(event[key], str) or not event[key].strip() or len(event[key]) > limit:
                raise ValueError(f'Event {key} must be a nonempty string of at most {limit} characters')


def validate_restored_state(value):
    if isinstance(value, dict) and value.get("truncated"):
        validate_state(value)  # User-authorized literal truncated evidence remains accepted.
    else:
        validate_bounded_state(value)


def validate_structured_state(state):
    fields = {'target_entity', 'transition_status', 'state_before', 'motion_or_interaction',
              'observed_state', 'state_after', 'state_change'}
    if not isinstance(state, dict) or set(state) != fields:
        raise ValueError('Structured state requires exactly seven training-schema fields')
    if not isinstance(state['target_entity'], str) or not state['target_entity'].strip():
        raise ValueError('Structured state requires a target_entity')
    for key in fields - {'target_entity', 'transition_status'}:
        if state[key] is not None and (not isinstance(state[key], str) or not state[key].strip()):
            raise ValueError(f'{key} must be a nonempty string or null')
    status = state['transition_status']
    if status not in ('explicit', 'partial', 'none'):
        raise ValueError('Invalid structured transition_status')
    if status == 'none' and any(state[k] is not None for k in ('state_before', 'state_after', 'state_change')):
        raise ValueError('A non-transition must have null before/after/change fields')
    if status == 'explicit' and any(state[k] is None for k in ('state_before', 'state_after', 'state_change')):
        raise ValueError('An explicit transition requires before/after/change evidence')


def state_observation(state):
    """Model-free equivalent of build_orchestrator_enhance_data_summary.py:overall_description."""
    validate_structured_state(state)
    parts = []
    for field, label in (('target_entity', 'Target'), ('state_before', 'Before'),
                         ('motion_or_interaction', 'Action or interaction'), ('observed_state', 'Observation'),
                         ('state_after', 'After'), ('state_change', 'Overall change')):
        value = state[field]
        if value is None:
            continue
        value = value.strip()
        parts.append(f'{label}: {value}' + ('' if value.endswith(('.', '!', '?')) else '.'))
    return dict(overall_description=' '.join(parts), transition_status=state['transition_status'])


def track_native(config, state, audit_path):
    if (not isinstance(state.get('objects'), list) or not state['objects']) and not (
            state.get('recognition_failure') or state.get('segmentation_skip_reason')):
        raise ValueError('track needs the recognized object list')
    object_evidence = state.get('recognition_failure') or state['objects']
    indices = track_frame_indices(state['frame_count'])
    frames = [Path(state['frames']) / f'{i:07d}.jpg' for i in indices]
    # This is the model-card contract, not a claim to reproduce the unavailable
    # PhysAD_VQA_sft_planB.jsonl instruction verbatim. No QA labels/options enter it.
    prompt = ('Inspect these eight video frames in chronological order and the segment object list. '
              'Describe object-centric state changes supported by the images. Preserve uncertainty; '
              'do not infer unseen events. Return only <state>{"state_changes": [...]}</state>. '
              'Write a compact event summary: merge repeated observations of the same transition '
              'into one event with a short description. Do not enumerate every object/frame pair '
              'or repeat an event for unrelated objects. Include distinct supported transitions; '
              'omit unchanged objects. Describe only these eight images, not imagined intermediate '
              'frames; any frame references must use the supplied source frame indices. '
              'Close the JSON and </state> tag within the output budget. '
              'Use at most 8 distinct events, combining related changes when necessary. '
              'Each event must have exactly two fields: object (at most 120 characters) and '
              'change (at most 3000 characters). Example: '
              '<state>{"state_changes":[{"object":"bottle","change":"The hand lifts the bottle."}]}</state>. '
              'Return an empty list when no changes are supported.\n'
              'Source frame indices in image order: ' + json.dumps(indices) + '\n'
              'Source FPS: ' + str(state['source_fps']) + '\nsegment objects:\n'
              + json.dumps(object_evidence, ensure_ascii=False))
    native = local_query(prompt, frames, validate=validate_restored_state, audit_path=audit_path,
                         protocol='state', max_new_tokens=4096, max_retry_tokens=4096,
                         max_attempts=1, accept_truncated_state=True,
                         system='You analyze visible object states and state changes in videos.')
    atomic_json(Path(audit_path).with_suffix('.state.json'),
                dict(native=native, sampled_source_frame_indices=indices,
                     source_fps=state['source_fps'], prompt_contract='model_card_not_exact_training_template'))
    return native


def orchestrator_observation(config, state, audit_path, *, question, graph_evidence, timing, native):
    object_evidence = state.get('recognition_failure') or state['objects']
    indices = track_frame_indices(state['frame_count'])
    frames = [Path(state['frames']) / f'{i:07d}.jpg' for i in indices]
    # Native VAD events do not contain all seven HanDyVQA structured-state fields.
    # Keep the original teacher's distinct visual state-construction operation,
    # using the general Instruct model, before applying model-free summarization.
    bridge_prompt = (
        'Construct structured state evidence for the question from the eight images and supplied observations. '
        'Question/options guide attention, not evidence; do not select an answer. '
        'Model-generated events are fallible observations, not verified facts; check them against the frames. '
        'A truncated specialist response is incomplete evidence. partial_description is its literal prefix; '
        'use only readable supported observations, never complete an unfinished statement or infer missing events. '
        'An empty recovered state_changes list does not mean no changes occurred. '
        'A status=failure entry means unavailable evidence, not no change; continue using the remaining images and observations. '
        'Preserve contradictions and uncertainty. Missing events or frames do not prove no change. '
        'Do not infer continuous tracking across missing evidence. '
        'Set transition_status: explicit means an observed change with supported before and after states; '
        'partial means supported motion/change with at least one uncertain endpoint; '
        'none means a supported property, condition or occurrence without a transition. '
        'For none, state_before, state_after and state_change must all be null. '
        'For partial, do not invent missing endpoints. Preserve visibly supported direction, manner, '
        'spatial relations, object parts and static properties. '
        'Return JSON with exactly these seven fields, using supported strings or null for nullable fields:\n'
        '{"target_entity":"entity", "transition_status":"explicit|partial|none", '
        '"state_before":null, "motion_or_interaction":null, "observed_state":null, '
        '"state_after":null, "state_change":null}\n'
        + json.dumps(dict(question=question, recognized_objects=object_evidence,
                          specialist=native, graph_evidence=graph_evidence, graph_timing=timing,
                          specialist_source_frame_indices=indices), ensure_ascii=False))
    structured = local_query(bridge_prompt, frames, validate=validate_structured_state,
                             audit_path=Path(audit_path).with_suffix('.structured-query.json'),
                             required_image_count=8)
    observation = structured if is_parse_failure(structured) else state_observation(structured)
    failures = [failure for item in graph_evidence if isinstance(item, dict)
                for failure in item.get('parse_failures', [])]
    if is_parse_failure(native):
        failures.append(native)
    if failures:
        observation = dict(observation, parse_failures=failures)
    if isinstance(native, dict) and native.get('truncated'):
        observation = dict(observation, specialist_evidence_complete=False, specialist_truncated=True)
    atomic_json(Path(audit_path).with_suffix('.structured-state.json'),
                dict(structured_state=structured, observation=observation,
                     conversion='build_orchestrator_enhance_data_summary.overall_description'))
    return observation

def track_observation(config, state, audit_path, *, question, graph_evidence, timing):
    from qwen_manager import QwenSingleton
    previous = os.environ.get('QWEN_MODEL_PATH')
    QwenSingleton.release()
    try:
        os.environ['QWEN_MODEL_PATH'] = config['track_model']
        native = track_native(config, state, audit_path)
        if Path(config['track_model']).resolve() != Path(config['qwen_model']).resolve():
            QwenSingleton.release()
        os.environ['QWEN_MODEL_PATH'] = config['qwen_model']
        return orchestrator_observation(config, state, audit_path, question=question,
                                  graph_evidence=graph_evidence, timing=timing, native=native)
    finally:
        QwenSingleton.release()
        if previous is None:
            os.environ.pop('QWEN_MODEL_PATH', None)
        else:
            os.environ['QWEN_MODEL_PATH'] = previous


def finish_tracking(prepare_only, config, state, audit_path, *, question, graph_evidence, timing):
    context = dict(config=config, state=state, audit_path=str(audit_path), question=question,
                   graph_evidence=graph_evidence, timing=timing)
    if prepare_only:
        atomic_json(Path(audit_path).with_suffix('.segment.json'), context)
        return context
    return track_observation(**context)


def mask_scan_settings(config):
    """SAM3 budgets are tool settings, not the SFT recognition frame count."""
    initial = config.get('segment_initial_scan_frames', 5)
    additional = config.get('segment_additional_scan_frames', 5)
    if type(initial) is not int or initial < 1 or type(additional) is not int or additional < 0:
        raise ValueError('segment scan counts require positive initial and nonnegative additional integers')
    return initial, additional


def scan_indices(frame_count, budget):
    if frame_count < 1 or budget < 1:
        raise ValueError('Recognition requires at least one video frame')
    return list(range(0, frame_count, max(1, frame_count // budget)))[:budget]


def prepare_bboxes(targets, proc, indices, prefix):
    from .eval_mask import BBoxGeometry
    geometry = BBoxGeometry()
    boxes = {}
    description = 'all of these visible entities: ' + '; '.join(targets)
    from PIL import Image
    def validate(value):
        if value is None:
            return
        if not isinstance(value, dict):
            raise ValueError('bbox must be a JSON object or null')
        coords = list(value.values())
        if len(coords) == 1 and isinstance(coords[0], list):
            coords = coords[0]
        if len(coords) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in coords):
            raise ValueError('bbox requires four finite coordinates')
    for index in indices:
        path = proc.get_frame_path(index)
        value = local_query(geometry.BBOX_PROMPT_TEMPLATE.format(object_desc=description), [path],
            validate=validate, audit_path=prefix.with_name(prefix.name + f'.bbox-{index:07d}.json'),
            max_attempts=2, max_new_tokens=4096, max_retry_tokens=4096, required_image_count=1)
        if is_parse_failure(value):
            # The native crop path falls back to full-image SAM3 on unavailable boxes.
            boxes[path] = None
        else:
            with Image.open(path) as im:
                width, height = im.size
            boxes[path] = geometry._parse_bbox(json.dumps(value), width, height, .1)
    class CachedBoxes:
        def locate_group_bbox(self, path, **kwargs):
            return boxes[path]
    return CachedBoxes()


def recognition(config, state, args, work):
    import numpy as np
    initial_scan, extra_scan = mask_scan_settings(config)
    source = Path(config['repo']) / 'annotate/vlm_mask_grounded_org.py'
    spec = importlib.util.spec_from_file_location('handy_segment', source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    proc = mod.InputProcessor(state['frames'], None, frame_index=0)
    first, _ = proc.process()
    from qwen_manager import QwenSingleton
    # The inventory remains complete; grounding is a separate visual operation.
    for key in ('mask', 'mask_source_frame', 'objects', 'segmentation_targets',
                'target_grounding', 'grounding_failure', 'segmentation_skip_reason',
                'mask_scan_audit', 'mask_scan_frame_indices', 'num_mask_scan_frames',
                'unresolved_entities'):
        state.pop(key, None)
    atomic_json(work / 'state.json', state)
    prefix = work.parent / os.environ.get('HANDY_TOOL_CALL_ID', 'segment')
    inventory_path = prefix.with_name(prefix.name + '.inventory.json')
    target_path = prefix.with_name(prefix.name + '.targets.json')
    try:
        objects = mod.VLMObjectDetector('qwen').detect_objects(first)
        if not isinstance(objects, list) or any(not isinstance(x, str) or not x.strip() for x in objects):
            raise ValueError('Recognition produced an invalid object list')
        state['objects'] = objects
        state['segmentation_targets'] = []
        atomic_json(inventory_path, dict(recognized_objects=objects, source_frame_indices=[0]))
        atomic_json(work / 'state.json', state)
        targets = objects
        grounding = None
        indices = []
        if objects and config.get('question_relevant_objects', False):
            interval = config.get('grounding_frame_interval', 10)
            if type(interval) is not int or interval < 1:
                raise ValueError('grounding_frame_interval must be a positive integer')
            indices = list(range(0, state['frame_count'], interval))
            frames = [Path(state['frames']) / f'{i:07d}.jpg' for i in indices]
            grounding = local_query(target_grounding_prompt(state['question'], objects), frames,
                validate=lambda value: validate_target_grounding(value, objects),
                audit_path=prefix.with_name(prefix.name + '.grounding.query.json'),
                required_image_count=len(frames), failure_operation='target_grounding')
            state['target_grounding'] = grounding
            if is_parse_failure(grounding):
                state['grounding_failure'] = grounding
                state['segmentation_skip_reason'] = 'grounding_response_unavailable'
                targets = []
            else:
                targets = [objects[item['inventory_index']] for item in grounding['selected_objects']]
        state['segmentation_targets'] = targets
        if not targets and not state.get('segmentation_skip_reason'):
            state['segmentation_skip_reason'] = 'no_relevant_targets' if objects else 'empty_inventory'
        atomic_json(target_path, dict(recognized_objects=objects, segmentation_targets=targets,
            inventory_count=len(objects), target_count=len(targets), grounding=grounding,
            selection_mode='two_step_visual_grounding' if config.get('question_relevant_objects', False) else 'all_objects',
            grounding_source_frame_indices=indices,
            segmentation_skip_reason=state.get('segmentation_skip_reason')))
        atomic_json(work / 'state.json', state)
    finally:
        # Both VLM steps finish before SAM3 is loaded on the tool GPU.
        QwenSingleton.release()
    if state.get('grounding_failure'):
        return dict(state['grounding_failure'], recognized_objects=objects)
    if not targets:
        return objects
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    segmenter = mod.SAM3Segmenter()
    segmenter._model = build_sam3_image_model(checkpoint_path=config['sam3_checkpoint'], load_from_HF=False)
    segmenter._processor = Sam3Processor(segmenter._model)
    # Existing SFT targets use num_scan_frames=1 for first-frame recognition.
    # It must never collapse the independent SAM3 scan to frame zero.
    anchor, mask, metadata = mod.scan_frames_for_objects(
        proc, targets, segmenter, num_frames_to_scan=initial_scan, threshold=.1,
        prefer_prompt_coverage=True, additional_frames_on_missing=extra_scan)
    metadata = metadata or {}
    usable = mask is not None and bool(np.any(mask > 0))
    mask_path = work / 'mask.png'
    state.update(mask_scan_audit=metadata.get('scan_audit', []),
                 mask_scan_frame_indices=metadata.get('scan_frame_indices', []),
                 num_mask_scan_frames=len(metadata.get('scan_frame_indices', [])),
                 unresolved_entities=metadata.get('unresolved_entities', targets))
    atomic_json(prefix.with_name(prefix.name + '.mask-scan.json'), dict(
        status='ok' if usable else 'empty_segmentation',
        requested_num_scan_frames=args['num_scan_frames'], num_recognition_frames=1,
        initial_scan_frames=initial_scan, additional_scan_frames=extra_scan,
        frames_dir=state['frames'], segmentation_targets=targets,
        mask_frame_id=int(anchor) if usable else None,
        mask_path=str(mask_path) if usable else None,
        mask_scan_audit=state['mask_scan_audit'],
        num_mask_scan_frames=state['num_mask_scan_frames'], segmentation_metadata=metadata))
    # Retain scan diagnostics even when no mask can initialize tracking.
    atomic_json(work / 'state.json', state)
    if not usable:
        raise ValueError('Recognition found objects but SAM3 produced no usable segmentation')
    mod.save_vos_mask(mask, str(mask_path))
    state.update(mask=str(mask_path), mask_source_frame=int(anchor))
    return objects


def validate_narrate(value):
    if not isinstance(value, dict) or not isinstance(value.get('narrate'), str) or not value['narrate'].strip():
        raise ValueError('Narrate model returned no valid narrate')
    g = value.get('grounding')
    if (not isinstance(g, dict) or not isinstance(g.get('scene_description'), str)
            or not g['scene_description'].strip()):
        raise ValueError('Narrate model returned invalid grounding')
    for key in ('recognized_objects', 'question_relevant_entities', 'relevant_interactions'):
        if not isinstance(g.get(key), list) or any(not isinstance(x, str) or not x.strip() for x in g[key]):
            raise ValueError(f'Narrate grounding has invalid {key}')


def validate_tracking(value):
    if (not isinstance(value, dict) or not isinstance(value.get('overall_description'), str)
            or not value['overall_description'].strip()
            or value.get('transition_status') not in ('explicit', 'partial', 'none')):
        raise ValueError('Tracking summary requires a nonempty overall_description string and '
                         'transition_status equal to explicit, partial, or none')


def narrate(state, args, question, audit_path):
    # The tool model sees the same frame interval/size convention as the policy.
    frames = sorted(Path(state['frames']).glob('*.jpg'))[::10]
    value = local_query(
        'Describe only visible evidence; question/options guide attention but are not evidence. '
        'Preserve uncertainty. Do not choose an answer or infer unseen events. Return JSON with '
        '"narrate" (a nonempty factual temporal description) and "grounding" (an object containing '
        '"recognized_objects" (string list), "scene_description" (string), '
        '"question_relevant_entities" (string list), "relevant_interactions" (string list)).\n'
        + json.dumps(dict(question=question, objects=args['objects'],
                          object_inventory_available=bool(state.get('objects')),
                          object_inventory_note='Objects are fallible recognition evidence. An empty list means '
                          'no usable object hints; describe visible entities directly from the frames.'),
                     ensure_ascii=False), frames,
        validate=validate_narrate, audit_path=audit_path)
    return value if is_parse_failure(value) else {'narrate': value['narrate'], 'grounding': value['grounding']}


def graph_config(config, call_dir, fps):
    from omegaconf import OmegaConf
    from .tool_backend import thirdparty_root
    vendor = thirdparty_root(config)
    cfg = OmegaConf.load(config['graph_config'])
    for key in ('intermdir', 'outdir', 'visdir', 'evaldir'):
        cfg.paths[key] = str(call_dir / key)
    for key, relative in (('data_dir', 'dataset'), ('image_dir', 'dataset/JPEGImages'),
                          ('anno_dir', 'dataset/Annotations'), ('split_dir', 'splits')):
        cfg.datasets.custom[key] = str(call_dir / relative)
    crop = vendor / 'Entity/Entityv2/CropFormer'
    cfg.entity_seg.cropformer.project_path = str(crop)
    cfg.entity_seg.cropformer.config_path = str(crop / 'configs/entityv2/entity_segmentation/cropformer_hornet_3x.yaml')
    cfg.entity_seg.cropformer.opts = ['MODEL.WEIGHTS', config['cropformer_checkpoint']]
    cfg.entity_seg.sam_automask.model_weights = config['sam2_checkpoint']
    cfg.tubelet.tracker.model_weights = config['sam2_checkpoint']
    cfg.tubelet.prox_tracker.model_weights = config['sam2_checkpoint']
    cfg.sem_sim.project_path = str(vendor / 'fc-clip')
    cfg.sem_sim.config_path = str(vendor / 'fc-clip/configs/coco/panoptic-segmentation/fcclip/fcclip_convnext_large_eval_ade20k.yaml')
    cfg.sem_sim.opts = ['MODEL.WEIGHTS', config['fcclip_checkpoint'],
                        'MODEL.FC_CLIP.CLIP_PRETRAINED_WEIGHTS', config['clip_checkpoint']]
    cfg.vlm.model_name = 'Qwen/local-general'  # General Instruct model for graph prompts.
    cfg.datasets.custom.fps = fps
    target = call_dir / 'base.yaml'
    OmegaConf.save(cfg, target)
    return target


def graph_commands(repo, cfg, name, anchor, hint, sample_interval=4):
    """Same five graph stages, preserving the allocated tool GPU in every child."""
    base = [sys.executable]
    common = ['-c', str(cfg), '-d', 'custom', '-s', name, '--mask_frame_id', str(anchor)]
    return [
        base + [str(repo / 'TubeletGraph/entity_segmentation/cropformer.py')] + common + ['--num_workers', '1', '--wid', '0'],
        base + [str(repo / 'TubeletGraph/tubelet/compute_tubelets_sam.py')] + common + ['--num_workers', '1', '--wid', '0'],
        base + [str(repo / 'TubeletGraph/semantic_sim/compute_sim_fcclip.py')] + common + ['--num_workers', '1', '--wid', '0', '-t', 'tubelets_custom_cropformer'],
        base + [str(repo / 'TubeletGraph/get_prediction.py')] + common + ['-m', 'Ours'],
        base + [str(repo / 'TubeletGraph/vlm/prompt_vlm.py'), '-c', str(cfg), '-p', f'custom-{name}-Ours',
                '--mask_frame_id', str(anchor), '--hint_str', hint, '--sample_interval', str(sample_interval)],
    ]


def tracking(config, state, args, question, call_dir, prepare_only=False):
    if not state.get('mask') or not Path(state['mask']).is_file():
        return dict(status='failure', failure_kind='segmentation', executed=False,
                    error='track skipped: segment supplied no usable segmentation mask',
                    cause=state.get('segmentation_failure') or state.get('segmentation_skip_reason'))
    from eval.build_custom_dataset import create_custom_dataset
    repo = Path(config['repo'])
    fps = args['fps']
    stride = config.get('tracking_source_stride')
    interval = config.get('state_change_sample_interval', 4)
    if type(interval) is not int or interval < 1:
        raise ValueError('state_change_sample_interval must be a positive integer')
    indices = (stride_indices(state['frame_count'], stride, state['mask_source_frame'])
               if stride is not None else
               sampled_indices(state['frame_count'], state['source_fps'], fps, state['mask_source_frame']))
    tracking_fps = state['source_fps'] / stride if stride is not None else fps
    frames = call_dir / 'frames'
    frames.mkdir()
    for index, source in enumerate(indices):
        (frames / f'{index:07d}.jpg').symlink_to(Path(state['frames']) / f'{source:07d}.jpg')
    anchor = indices.index(state['mask_source_frame'])
    base = graph_config(config, call_dir, tracking_fps)
    cfg, name = create_custom_dataset(str(base), str(frames), state['mask'], fps=tracking_fps)
    # An empty hint selects the ordinary visual prompt; the legacy nonempty-hint
    # branch claims to contain a ground-truth anomaly label and is inappropriate here.
    hint = ''
    mapping_path = call_dir.parent.parent / (call_dir.name + '.frame-mapping.json')
    mapping = dict(sampled_source_frame_indices=indices, source_fps=state['source_fps'], requested_fps=fps,
                   tracking_source_stride=stride, state_change_sample_interval=interval,
                   nominal_tracking_fps=tracking_fps, segmentation_sample_index=anchor)
    atomic_json(mapping_path, mapping)
    for command in graph_commands(repo, Path(cfg).resolve(), name, anchor, hint, interval):
        subprocess.run(command, cwd=call_dir, check=True,
                       env=dict(os.environ, HANDY_FRAME_MAPPING=str(mapping_path.resolve())))
    output = call_dir / 'outdir' / f'custom-{name}-Ours_Qwen_local-general'
    files = sorted(output.glob('*.json'))
    if not files:
        raise ValueError('Tracking produced no semantic prediction files')
    evidence = []
    for file in files:
        data = json.loads(file.read_text())
        if not isinstance(data.get('obj_info'), dict) or not isinstance(data.get('state_change_events'), list):
            raise ValueError(f'Incomplete tracking semantics: {file.name}')
        evidence.append(dict(file=file.name, objects=data['obj_info'], state_changes=data['state_change_events'],
                             parse_failures=data.get('parse_failures', []),
                             state_analysis=data.get('state_analysis', {'status': 'completed'})))
    atomic_json(call_dir.parent.parent / (call_dir.name + '.evidence.json'), dict(evidence=evidence, timing=mapping))
    # Keep graph evidence for audit. The specialist independently observes pixels
    # in its trained modality instead of summarizing a text-only graph transcript.
    return finish_tracking(prepare_only, config, state, call_dir.parent.parent / (call_dir.name + '.query.json'),
                              question=question, graph_evidence=evidence, timing=mapping)


def execute(request):
    config, row = request['config'], request['row']
    repo, work = Path(config['repo']), Path(request['work'])
    sys.path.insert(0, str(repo))
    os.environ['QWEN_MODEL_PATH'] = config['qwen_model']
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    question = json.loads(row['instruction'].rsplit('\n\n', 1)[1])
    action = {'name': request['tool'], 'arguments': request['arguments']}
    parse_action('<think>Validate</think><tool>' + json.dumps(action) + '</tool>', len(question['options']))
    state_path = work / 'state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state['input'] != row['input']:
            raise ValueError('Tool state belongs to a different input')
    else:
        state = dict(input=row['input'], **decode_video(row['input'], work / 'source_frames'))
        atomic_json(state_path, state)
    call_dir = work / request['call_id']
    call_dir.mkdir()
    os.chdir(call_dir)
    if action['name'] == 'segment':
        state['question'] = question
        # Clear stale state before invoking a model that may fail.
        for key in ('mask', 'mask_source_frame', 'objects', 'recognition_failure', 'segmentation_targets',
                    'target_grounding', 'grounding_failure', 'segmentation_skip_reason'):
            state.pop(key, None)
        atomic_json(state_path, state)
        try:
            result = recognition(config, state, action['arguments'], work)
        except ValueError as exc:
            payload = failure_payload(exc, [os.environ.get('HANDY_VLM_LOG_DIR')])
            if not continue_parse_failures() or payload['failure_kind'] != 'response_format':
                raise
            result = dict(payload, status='failure')
            state['recognition_failure'] = result
    elif action['name'] == 'narrate':
        from .rollout import validate_narrate_objects
        action['arguments'] = validate_narrate_objects(action['arguments'], state.get('objects'))
        result = narrate(state, action['arguments'], question,
                         work.parent / (call_dir.name + '.query.json'))
    else:
        result = tracking(config, state, action['arguments'], question, call_dir,
                          prepare_only=request.get('phase') == 'prepare_track')
    atomic_json(state_path, state)
    return result


def failure_payload(exc, diagnostic_directories=()):
    """Classify a failed call from committed evidence, not exception wording."""
    diagnostics = []
    for directory in diagnostic_directories:
        if directory:
            for path in Path(directory).glob('*.json'):
                record = json.loads(path.read_text())
                if record.get('status') in ('parse_error', 'call_error'):
                    diagnostics.append(dict(path=str(path), status=record['status']))
    dependency_error = isinstance(exc, (ImportError, ModuleNotFoundError)) or 'requires `accelerate`' in str(exc)
    response_error = isinstance(exc, ResponseFormatError) or (
        isinstance(exc, ValueError) and diagnostics
        and all(d['status'] == 'parse_error' for d in diagnostics))
    return {'error': f'{type(exc).__name__}: {exc}',
            'failure_kind': 'dependency' if dependency_error else 'response_format' if response_error else 'execution',
            'diagnostics': diagnostics}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request', required=True)
    p.add_argument('--response', required=True)
    args = p.parse_args()
    response = Path(args.response).resolve()
    try:
        observation = execute(json.loads(Path(args.request).read_text()))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        # Graph tools run in another process; diagnostics are scoped to this call.
        payload = failure_payload(exc, [os.environ.get(variable) for variable in
                                   ('HANDY_STATE_CHANGE_LOG_DIR', 'HANDY_VLM_LOG_DIR')])
        if payload['failure_kind'] == 'response_format' and continue_parse_failures():
            atomic_json(response, {'observation': dict(payload, status='failure')})
            return
        atomic_json(response, payload)
        raise SystemExit(1)
    atomic_json(response, {'observation': observation})


if __name__ == '__main__':
    main()
