"""Replace exact repeated event content with reversible, in-place references."""
import copy

from task_data import dumps, loads


ENCODING = "lossless_event_references_v1"
RULE = ("repeat_of is a zero-based index in events. Copy that event, then replace fields from overrides. "
        "Each entry is a separate occurrence. The list preserves the original order and occurrence count.")
# All other fields participate in the exact-match key, including unknown fields.
TIME_FIELDS = frozenset({
    "start_frame", "end_frame", "start_source_frame", "end_source_frame",
    "start_time_seconds", "end_time_seconds", "analysis_frame_idx", "analysis_source_frame",
    "analysis_time_seconds", "object_start_frame_idx", "object_start_source_frame", "object_start_time_seconds",
})


def _is_reference(value):
    return isinstance(value, dict) and set(value) == {"repeat_of", "overrides"}


def expand_events(value):
    if isinstance(value, list):
        return copy.deepcopy(value)
    if (not isinstance(value, dict) or set(value) != {"encoding", "reference_rule", "events"}
            or value["encoding"] != ENCODING or value["reference_rule"] != RULE
            or not isinstance(value["events"], list)):
        raise ValueError("Invalid lossless event encoding")
    result = []
    for position, record in enumerate(value["events"]):
        if not _is_reference(record):
            result.append(copy.deepcopy(record))
            continue
        index, overrides = record["repeat_of"], record["overrides"]
        if type(index) is not int or not 0 <= index < position:
            raise ValueError("An event reference must identify an earlier event")
        base = result[index]
        if (not isinstance(base, dict) or not isinstance(overrides, dict)
                or not set(overrides) <= TIME_FIELDS or not set(overrides) <= set(base)):
            raise ValueError("Event overrides must contain existing time or frame fields")
        restored = copy.deepcopy(base)
        restored.update(copy.deepcopy(overrides))
        result.append(restored)
    return result


def compact_events(events):
    """Preserve strings, values, types, dictionary order, list order, and multiplicity."""
    if not isinstance(events, list):
        raise ValueError("Expected an event list")
    original = copy.deepcopy(events)
    # A source record that resembles a reference remains literal, without compression.
    if any(_is_reference(event) for event in events):
        return original
    seen, encoded = {}, []
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            encoded.append(copy.deepcopy(event))
            continue
        fixed = {key: value for key, value in event.items() if key not in TIME_FIELDS}
        # Field order is part of the key, so restoration reproduces the legacy JSON text.
        key = dumps([list(event), fixed])
        if key not in seen:
            seen[key] = index
            encoded.append(copy.deepcopy(event))
            continue
        first_index = seen[key]
        first = events[first_index]
        overrides = {key: copy.deepcopy(value) for key, value in event.items()
                     if key in TIME_FIELDS and dumps(value) != dumps(first[key])}
        reference = {"repeat_of": first_index, "overrides": overrides}
        encoded.append(reference if len(dumps(reference).encode()) < len(dumps(event).encode()) else copy.deepcopy(event))
    candidate = {"encoding": ENCODING, "reference_rule": RULE, "events": encoded}
    if len(dumps(candidate).encode()) >= len(dumps(original).encode()):
        return original
    if dumps(expand_events(candidate)) != dumps(original):
        raise ValueError("Lossless verification failed. No compressed events can be exported")
    return candidate


def transform_samples(samples, *, restore=False):
    """Change only the track observation in history. Keep all other SFT fields intact."""
    result = copy.deepcopy(samples)
    for sample in result:
        history = sample["history"]
        if len(history) < 3:
            continue
        text = history[2][1]
        prefix, suffix = "<information>", "</information>"
        if not text.startswith(prefix) or not text.endswith(suffix):
            raise ValueError("The track observation must use information tags")
        observation = loads(text[len(prefix):-len(suffix)])
        changed = False
        for key in ("state_changes", "identified_events"):
            value = observation[key]
            converted = expand_events(value) if restore else compact_events(value)
            if dumps(converted) != dumps(value):
                observation[key] = converted
                changed = True
        if changed:
            history[2][1] = prefix + dumps(observation) + suffix
    return result


def compact_samples(samples):
    result = transform_samples(samples)
    if dumps(transform_samples(result, restore=True)) != dumps(samples):
        raise ValueError("Lossless verification failed. No SFT samples can be exported")
    return result
