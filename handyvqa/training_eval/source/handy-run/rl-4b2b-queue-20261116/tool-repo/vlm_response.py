"""Strict response decoding shared by the local VLM tools; no model dependencies.

Only documented envelopes are removed. Reasoning is never searched for an
answer, and malformed structured responses never fall back to invented fields.
"""
import ast
import json
import math
import os
from pathlib import Path
import re


class ResponseFormatError(ValueError):
    """A received model response cannot be parsed; not a runtime/model-load error."""


def continue_parse_failures():
    return os.environ.get('HANDY_RESPONSE_ERROR_POLICY', os.environ.get('RESPONSE_ERROR_POLICY', 'stop')) == 'continue'


def parse_failure(operation, diagnostics=()):
    """Missing evidence, never a substitute no-change/negative observation."""
    return dict(status='failure', failure_kind='response_format', operation=operation,
                error='VLM response could not be parsed; evidence from this step is unavailable.',
                diagnostics=[str(path) for path in diagnostics])


def is_parse_failure(value):
    return isinstance(value, dict) and value.get('status') == 'failure' and value.get('failure_kind') == 'response_format'


def diagnostic_parse_failures(directories, instance_id=None):
    failures = []
    for directory in directories:
        if not directory:
            continue
        for path in sorted(Path(directory).glob('*.json')):
            record = loads(path.read_text())
            metadata = record.get('metadata', {})
            if (record.get('status') == 'parse_error'
                    and (instance_id is None or metadata.get('instance_id') == instance_id)):
                coordinates = {key:metadata[key] for key in ('sample_id','instance_id','object_idx',
                    'frame_ids','source_frame_ids','frame_timestamps_seconds') if key in metadata}
                failures.append(dict(parse_failure(metadata.get('operation', 'vlm'), [path]), metadata=coordinates))
    return failures


def unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f'Duplicate JSON field: {key}')
        value[key] = item
    return value


def _invalid_constant(value):
    raise ValueError(f'Invalid JSON constant: {value}')


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'Nonfinite JSON number: {value}')
    return result


def loads(text):
    # Decoder recursion and lone Unicode surrogates are response-format errors,
    # not reasons to kill a training worker (or fail later during UTF-8 logging).
    try:
        value = json.loads(text, object_pairs_hook=unique_object, parse_constant=_invalid_constant,
                           parse_float=_finite_float)
        pending = [(value, 0)]
        while pending:
            item, depth = pending.pop()
            if depth > 64:
                raise ValueError('JSON response exceeds the nesting limit of 64')
            if isinstance(item, str):
                item.encode('utf-8')
            elif isinstance(item, dict):
                pending.extend((v, depth + 1) for pair in item.items() for v in pair)
            elif isinstance(item, list):
                pending.extend((v, depth + 1) for v in item)
        return value
    except (RecursionError, UnicodeError) as exc:
        raise ValueError('Invalid JSON response nesting or Unicode') from exc


def unwrap_response(raw, *, required_tag=None, optional_tag=None):
    """Decode complete think/answer/fence envelopes, retaining required state tags."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('Missing VLM response')
    text = raw.strip()
    seen = set()
    for _ in range(8):
        if text.startswith('<think>'):
            match = re.fullmatch(r'<think>((?:(?!</?think>).)*)</think>\s*(.*)', text, re.S)
            if not match or 'think' in seen:
                raise ValueError('Expected one complete reasoning block')
            seen.add('think')
            text = match[2].strip()
        elif text.startswith('```'):
            match = re.fullmatch(r'```(?:json|text|python)?[ \t]*\n(.*?)\n?```', text, re.S | re.I)
            if not match:
                raise ValueError('Invalid Markdown response fence')
            text = match[1].strip()
        elif text.startswith(('<answer>', '<state>')):
            match = re.fullmatch(r'<(answer|state)>(.*?)</\1>', text, re.S)
            if (not match or match[1] in seen
                    or re.search(r'</?' + match[1] + '>', match[2])):
                raise ValueError('Expected one complete answer/state block')
            tag = match[1]
            if tag == 'state' and required_tag != 'state' and optional_tag != 'state':
                raise ValueError('Unexpected <state> response')
            seen.add(tag)
            text = match[2].strip()
        else:
            break
    else:
        raise ValueError('Too many response envelopes')
    if not text:
        raise ValueError('Empty VLM answer')
    if required_tag and required_tag not in seen:
        raise ValueError(f'Expected exactly <{required_tag}> JSON </{required_tag}>')
    return text


def parse_json_response(raw, *, required_tag=None):
    return loads(unwrap_response(raw, required_tag=required_tag))


def parse_state_response(raw):
    """Equivalent native JSON with optional state/answer/fence envelopes.

    The caller validates state_changes. Never interpret pairwise STATE_CHANGED
    as the specialist's event list, or repair incomplete/contradictory output.
    """
    return loads(unwrap_response(raw, optional_tag='state'))


def normalize_field_heading(line):
    """Remove Markdown around a field heading, leaving evidence text intact."""
    match = re.fullmatch(r'\s*(?:\*\*|__)([A-Za-z_]+)(:?)\s*(?:\*\*|__)(\s*:)?\s*(.*)', line)
    if match and (match[2] or match[3]):
        return match[1] + ': ' + match[4]
    return line


def _fields(raw, required, *, allow_annotations=False):
    text = unwrap_response(raw)
    if text.startswith(('{', '[', '"')):
        value = loads(text)
        if not isinstance(value, dict):
            raise ValueError('Expected a JSON object of named fields')
        pairs = value.items()
    else:
        pairs = []
        for line in text.splitlines():
            if not line.strip():
                continue
            key, sep, value = normalize_field_heading(line).strip().partition(':')
            if not sep or key.upper() not in required:
                if allow_annotations:
                    # Identification also requests BBOX and may append notes.
                    # Preserve the original three-field extraction semantics;
                    # annotations never substitute for missing required fields.
                    continue
                raise ValueError('Expected named field lines or a JSON object')
            pairs.append((key, value.strip()))
    value = unique_object((key.upper(), item) for key, item in pairs)
    for key in required:
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError(f'Missing or invalid {key}')
    return {key: value[key].strip() for key in required}


def parse_identification(raw):
    value = _fields(raw, ('OBJECT', 'STATE', 'MATERIAL'), allow_annotations=True)
    return dict(desc=value['OBJECT'], initial_state=value['STATE'], material=value['MATERIAL'])


def parse_interaction(raw):
    value = _fields(raw, ('CONTACT_TYPE', 'FORCE_DIRECTION', 'VISIBLE_EFFECT', 'ACTION_VERB'), allow_annotations=True)
    return {key.lower(): item for key, item in value.items()}


def parse_yes_no(raw):
    """Use an explicit leading answer; trailing explanation is not an answer."""
    text = unwrap_response(raw)
    if text.startswith(('{', '[', '"')):
        value = loads(text)
        if isinstance(value, dict):
            value = unique_object((key.lower(), item) for key, item in value.items())
            if set(value) != {'answer'}:
                raise ValueError('Yes/no JSON requires exactly the answer field')
            value = value['answer']
        if not isinstance(value, str):
            raise ValueError('Yes/no answer must be a string')
        text = value
    # Normalize only the explicit leading answer, never scan explanatory prose.
    text = re.sub(r'^(\s*)(\*\*|__)([^\n]+?)\2', r'\1\3', text)
    text = text.strip().lower().removeprefix('answer:').strip()
    text = re.sub(r'^(\*\*|__)([^\n]+?)\1', r'\2', text).strip()
    # Require a complete leading answer, not a substring such as 'yesterday',
    # 'not visible', or an ambiguous 'yes and no'. A sentence/line boundary
    # separates the answer from any explanation (including 'no motion blur').
    match = re.match(r'^(yes|no|not sure)[ \t]*(?=$|[.!?,:;\r\n])', text)
    if not match:
        raise ValueError('Expected yes, no, or not sure')
    return match[1]


def parse_objects(raw):
    text = unwrap_response(raw)
    if text.startswith(('[', '{', '"')):
        objects = loads(text)
    else:
        # Preserve explicit numbered/bulleted lists, never arbitrary error prose.
        objects = []
        for line in text.splitlines():
            match = re.fullmatch(r'\s*(?:[-*•]|\d+[.)])\s+(.+?)\s*', line)
            if not match:
                raise ValueError('Recognition requires a JSON array or an explicit object list')
            objects.append(match[1].strip('"'))
    if not isinstance(objects, list) or any(not isinstance(x, str) or not x.strip() for x in objects):
        raise ValueError('Recognition objects must be nonempty strings')
    return [x.strip() for x in objects]


def parse_object_action(raw):
    text = unwrap_response(raw)
    # The original pipeline also accepted a (prior description, object, action)
    # tuple. Preserve that format without inventing material-release evidence.
    if text.startswith('('):
        try:
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError) as exc:
            raise ValueError('Malformed legacy object/action tuple') from exc
    else:
        value = loads(text)
    if isinstance(value, (tuple, list)):
        if len(value) != 3 or any(not isinstance(x, str) or not x.strip() for x in value):
            raise ValueError('Legacy object/action tuple requires three nonempty strings')
        return dict(prior_desc=value[0].strip(), desc=value[1].strip(), action=value[2].strip())
    if not isinstance(value, dict):
        raise ValueError('Object/action response must be a JSON object or legacy tuple')
    for key in ('action', 'object_change', 'material_released'):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError(f'Missing or invalid {key}')
    if not re.match(r'^(yes|no)(?:$|[\s,:;.\-])', value['material_released'].strip(), re.I):
        raise ValueError('material_released must start with yes or no')
    return dict(desc=value['object_change'].strip(), action=value['action'].strip(),
                material_released=value['material_released'].strip())
