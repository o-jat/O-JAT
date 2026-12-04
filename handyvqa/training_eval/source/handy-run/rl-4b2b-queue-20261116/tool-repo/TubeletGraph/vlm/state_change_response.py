"""State-change response parsing and durable per-call diagnostics (no model code)."""
import json
import os
from pathlib import Path
import re
import time
import uuid

try:  # Standalone TubeletGraph scripts and the GU_SFT package use different roots.
    from vlm_response import unwrap_response, loads, normalize_field_heading
except ModuleNotFoundError:
    from TubeletGraph.vlm_response import unwrap_response, loads, normalize_field_heading


REQUIRED = ('STATE_CHANGED', 'CHANGE_TYPE', 'CHANGE_DESCRIPTION')
CHANGE_TYPES = {'movement', 'deformation', 'material_release', 'surface_change',
                'size_change', 'none', 'difference_within_same_type_objects', 'interaction_fail'}

# Match explicit headings, not mentions of "final answer" inside a description.
CONCLUSION_HEADING = re.compile(
    r'^[ \t#*_\-✅✓✔]*(?:final\s+(?:answer|conclusion|assessment|result)|'
    r'(?:overall\s+)?conclusion|in\s+conclusion|(?:in\s+)?summary)'
    r'[ \t*_]*(?:\([^\n)]*\)[ \t*_]*)?'
    r'(?::[ \t*_]*|[ \t*_]*$)', re.I | re.M)


def select_state_report(text):
    """Prefer the last explicit conclusion heading; otherwise use the first report."""
    if text.startswith(('{', '[', '"')):
        return text
    headings = list(CONCLUSION_HEADING.finditer(text))
    if headings:
        # An incomplete designated final answer must not silently fall back to
        # earlier reasoning. The normal field validation will reject it.
        return unwrap_response(text[headings[-1].end():].strip())
    return text


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'Duplicate state-change field: {key}')
        obj[key] = value
    return obj


def parse_state_change_response(raw):
    """Read an explicit final report, else the first; allow mixed change types."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('Missing STATE_CHANGED response')
    text = select_state_report(unwrap_response(raw))
    if text.startswith(('{', '[', '"')):
        # A malformed JSON response must never fall back to a default "no".
        value = loads(text)
        if isinstance(value, str):
            return parse_state_change_response(value)
        if not isinstance(value, dict):
            raise ValueError('State-change JSON must be an object')
    else:
        pairs = []
        seen = set()
        description_open = False
        for line in text.splitlines():
            key, sep, value = normalize_field_heading(line).strip().partition(':')
            if sep and key in (*REQUIRED, 'CHANGE_SEVERITY'):
                # Alternative reports after the first description are reasoning,
                # not replacements for the first report. Never mix their fields.
                if key in seen and 'CHANGE_DESCRIPTION' in seen:
                    break
                pairs.append((key, value.strip()))
                seen.add(key)
                description_open = key == 'CHANGE_DESCRIPTION'
            elif description_open and line.strip():
                # A description may span lines; explicit annotations are separate.
                if re.match(r'^(?:\(|\*\*(?:Note|MULTIOBJECT)|Note:)', line.strip(), re.I):
                    description_open = False
                else:
                    name, description = pairs[-1]
                    pairs[-1] = (name, (description + '\n' + line.strip()).strip())
        value = _unique_object(pairs)
    for key in REQUIRED:
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError(f'Missing or invalid {key}')
    flag = value['STATE_CHANGED'].strip().lower()
    if flag not in ('yes', 'no'):
        raise ValueError('STATE_CHANGED must be yes or no')
    change_type = value['CHANGE_TYPE'].strip()
    types = [part.strip().lower() for part in
             re.split(r'\s*(?:[/,+&;|]|\band\b)\s*', change_type, flags=re.I)]
    if any(part not in CHANGE_TYPES for part in types):
        raise ValueError('Invalid CHANGE_TYPE')
    if len(types) > 1 and 'none' in types:
        raise ValueError('CHANGE_TYPE none cannot be combined with other types')
    if flag == 'yes' and types == ['none']:
        raise ValueError('STATE_CHANGED yes requires a non-none CHANGE_TYPE')
    severity = value.get('CHANGE_SEVERITY', 'none')
    if not isinstance(severity, str) or severity.strip().lower() not in ('none', 'slight', 'moderate', 'severe'):
        raise ValueError('Invalid CHANGE_SEVERITY')
    return dict(STATE_CHANGED=flag, CHANGE_TYPE=change_type,
                CHANGE_DESCRIPTION=value['CHANGE_DESCRIPTION'].strip(),
                CHANGE_SEVERITY=severity.strip().lower())


def frame_metadata(frame_ids, mapping=None, fps=None):
    mapping = mapping or {}
    indices = mapping.get('sampled_source_frame_indices')
    rate = mapping.get('source_fps') if indices is not None else fps
    source = [indices[i] for i in frame_ids] if indices is not None else list(frame_ids)
    return dict(frame_ids=list(frame_ids), source_frame_ids=source,
                frame_timestamps_seconds=[i / rate for i in source] if rate and rate > 0 else [None] * len(source),
                timestamp_basis='source_video' if indices is not None else ('configured_fps' if rate else 'unavailable'))


class StateChangeDiagnostic:
    """Only explicit call metadata is logged; credentials/client objects are not."""
    def __init__(self, directory, metadata, secrets=()):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / (uuid.uuid4().hex + '.json')
        self.secrets = tuple(x for x in secrets if isinstance(x, str) and x)
        self.record = dict(metadata=metadata, created_at_unix=time.time(), status='requested', raw_response=None)
        self.save()

    def _clean(self, value):
        if isinstance(value, str):
            for secret in self.secrets:
                if secret in value:
                    self.record['credentials_redacted'] = True
                    value = value.replace(secret, '[REDACTED_CREDENTIAL]')
            return value
        if isinstance(value, dict):
            return {k: self._clean(v) for k, v in list(value.items())}
        if isinstance(value, list):
            return [self._clean(v) for v in value]
        return value

    def save(self, **updates):
        self.record.update(updates)
        cleaned = self._clean(self.record)
        if self.record.get('credentials_redacted'):
            cleaned['credentials_redacted'] = True
        temporary = self.path.with_suffix('.tmp')
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as stream:
            json.dump(cleaned, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)

    def receive(self, raw):
        # Commit the complete response before the parser is invoked.
        self.save(status='received', raw_response=raw)

    def parsed(self, value):
        self.save(status='parsed', parsed_response=value)

    def failed(self, error, *, parsing):
        self.save(status='parse_error' if parsing else 'call_error',
                  result_status='failure',
                  parser_error=f'{type(error).__name__}: {error}' if parsing else None,
                  call_error=f'{type(error).__name__}: {error}' if not parsing else None)
