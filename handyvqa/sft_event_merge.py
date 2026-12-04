"""Lossless event groups with exact shared frame coordinates and source times."""
import copy

from task_data import dumps, loads
from sft_lossless import TIME_FIELDS, compact_events, expand_events

META = "_compact_merge"
ENCODING = "lossless_event_groups_v1"
RULE = ("Each clip is a separate occurrence. Its first value is the original zero-based event index. "
        "Remaining values follow the schema's clip_fields. Copy shared fields and clip fields. "
        "For each mapped field, use its frame field to find the named value in frame_map. "
        "Restore field_order, then restore event order by original index. Literal entries contain an index and an unchanged event. "
        "Groups share exact content. They do not imply continuous motion or object identity beyond the supplied fields.")
EVENT_FIELDS = ("state_changes", "identified_events")
COORDINATES = {
    "start_source_frame": ("start_frame", "source_frame"),
    "start_time_seconds": ("start_frame", "time_seconds"),
    "end_source_frame": ("end_frame", "source_frame"),
    "end_time_seconds": ("end_frame", "time_seconds"),
    "analysis_source_frame": ("analysis_frame_idx", "source_frame"),
    "analysis_time_seconds": ("analysis_frame_idx", "time_seconds"),
    "object_start_source_frame": ("object_start_frame_idx", "source_frame"),
    "object_start_time_seconds": ("object_start_frame_idx", "time_seconds"),
}


def _size(value):
    return len(dumps(value).encode("utf-8"))


def _frame_key(value):
    return str(value) if type(value) is int and value >= 0 else None


def _axis(observation):
    result = {}
    for key in EVENT_FIELDS:
        for event in observation[key]:
            if not isinstance(event, dict):
                continue
            for field, (frame_field, coordinate) in COORDINATES.items():
                index = _frame_key(event.get(frame_field))
                if index is not None and field in event:
                    result.setdefault(index, {}).setdefault(coordinate, copy.deepcopy(event[field]))
    return result


def _group_events(events, axis):
    schemas, schema_ids, groups, group_ids, literals = [], {}, [], {}, []
    used = set()
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            literals.append([index, copy.deepcopy(event)])
            continue
        mapped = {}
        for field, (frame_field, coordinate) in COORDINATES.items():
            frame = _frame_key(event.get(frame_field))
            if (field in event and coordinate in axis.get(frame, {})
                    and dumps(event[field]) == dumps(axis[frame][coordinate])):
                mapped[field] = [frame_field, coordinate]
                used.add((frame, coordinate))
        clip_fields = [key for key in event if key in TIME_FIELDS and key not in mapped]
        shared = {key: copy.deepcopy(value) for key, value in event.items() if key not in TIME_FIELDS}
        schema = {"field_order": list(event), "clip_fields": clip_fields, "mapped_fields": mapped}
        schema_key = dumps(schema)
        if schema_key not in schema_ids:
            schema_ids[schema_key] = len(schemas)
            schemas.append(schema)
        schema_id = schema_ids[schema_key]
        group_key = dumps([schema_id, shared])
        if group_key not in group_ids:
            group_ids[group_key] = len(groups)
            groups.append({"schema": schema_id, "shared": shared, "clips": []})
        groups[group_ids[group_key]]["clips"].append([index] + [copy.deepcopy(event[key]) for key in clip_fields])
    return {"count": len(events), "schemas": schemas, "groups": groups, "literals": literals}, used


def _group_observation(observation, axis):
    result, used, any_groups = copy.deepcopy(observation), set(), False
    for key in EVENT_FIELDS:
        grouped, references = _group_events(observation[key], axis)
        if _size(grouped) < _size(observation[key]):
            result[key] = grouped
            used.update(references)
            any_groups = True
    if any_groups:
        # Save only coordinates that at least one compressed event actually uses.
        needed = {frame: {key: value for key, value in values.items() if (frame, key) in used}
                  for frame, values in axis.items()}
        result[META] = {"encoding": ENCODING, "reference_rule": RULE,
                        "frame_map": {frame: values for frame, values in needed.items() if values}}
    return result


def _fields(value):
    return (isinstance(value, list) and all(isinstance(key, str) for key in value)
            and len(set(value)) == len(value))


def _expand_grouped(value, axis):
    if isinstance(value, list):
        return copy.deepcopy(value)
    if not isinstance(value, dict) or set(value) != {"count", "schemas", "groups", "literals"}:
        raise ValueError("Invalid grouped event list")
    count, schemas, groups, literals = (value[key] for key in ("count", "schemas", "groups", "literals"))
    if (type(count) is not int or count < 0 or not isinstance(schemas, list)
            or not isinstance(groups, list) or not isinstance(literals, list)):
        raise ValueError("Invalid event count or group arrays")
    restored = {}
    def insert(index, event):
        if type(index) is not int or not 0 <= index < count or index in restored:
            raise ValueError("Event indices must be unique and within the original list")
        restored[index] = event
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"schema", "shared", "clips"}:
            raise ValueError("Invalid event group")
        schema_id = group["schema"]
        if type(schema_id) is not int or not 0 <= schema_id < len(schemas):
            raise ValueError("The group refers to an invalid schema")
        schema, shared, clips = schemas[schema_id], group["shared"], group["clips"]
        if (not isinstance(schema, dict) or set(schema) != {"field_order", "clip_fields", "mapped_fields"}
                or not isinstance(shared, dict) or not isinstance(clips, list)):
            raise ValueError("Invalid group schema or content")
        order, fields, mapped = (schema[key] for key in ("field_order", "clip_fields", "mapped_fields"))
        if not _fields(order) or not _fields(fields) or not isinstance(mapped, dict):
            raise ValueError("Invalid schema fields")
        if (set(shared) & (set(fields) | set(mapped)) or set(fields) & set(mapped)
                or set(order) != set(shared) | set(fields) | set(mapped)):
            raise ValueError("The schema fields must form a complete, non-overlapping event")
        if not set(fields) <= TIME_FIELDS or not set(mapped) <= set(COORDINATES):
            raise ValueError("Only time and frame fields can use clip columns or frame mappings")
        for field, mapping in mapped.items():
            if mapping != list(COORDINATES[field]) or mapping[0] not in fields:
                raise ValueError("Invalid source-time mapping")
        for clip in clips:
            if not isinstance(clip, list) or len(clip) != len(fields) + 1:
                raise ValueError("A clip must contain its original index and all clip fields")
            event = copy.deepcopy(shared)
            event.update(zip(fields, copy.deepcopy(clip[1:])))
            for field, (frame_field, coordinate) in mapped.items():
                frame = _frame_key(event[frame_field])
                if frame not in axis or coordinate not in axis[frame]:
                    raise ValueError("A clip refers to a missing frame coordinate")
                event[field] = copy.deepcopy(axis[frame][coordinate])
            insert(clip[0], {key: event[key] for key in order})
    for literal in literals:
        if not isinstance(literal, list) or len(literal) != 2:
            raise ValueError("A literal entry must contain an index and its event")
        insert(literal[0], copy.deepcopy(literal[1]))
    if len(restored) != count:
        raise ValueError("The grouped data is missing event occurrences")
    return [restored[index] for index in range(count)]


def expand_observation(observation):
    result = copy.deepcopy(observation)
    if META not in result:
        # Also restore the first compacted version or an unchanged observation.
        for key in EVENT_FIELDS:
            result[key] = expand_events(result[key])
        return result
    metadata = result.pop(META)
    if (not isinstance(metadata, dict) or set(metadata) != {"encoding", "reference_rule", "frame_map"}
            or metadata["encoding"] != ENCODING or metadata["reference_rule"] != RULE
            or not isinstance(metadata["frame_map"], dict)):
        raise ValueError("Invalid event-group metadata")
    axis = metadata["frame_map"]
    for frame, values in axis.items():
        if (not isinstance(frame, str) or not frame.isascii() or not frame.isdigit() or str(int(frame)) != frame
                or not isinstance(values, dict) or not set(values) <= {"source_frame", "time_seconds"}):
            raise ValueError("Invalid frame-map entry")
    for key in EVENT_FIELDS:
        result[key] = _expand_grouped(result[key], axis)
    return result


def compact_observation(observation):
    if not isinstance(observation, dict) or META in observation:
        raise ValueError("Expected an original track observation without event-group metadata")
    if any(not isinstance(observation.get(key), list) for key in EVENT_FIELDS):
        raise ValueError("Expected original state-change and interaction lists")
    original = copy.deepcopy(observation)
    previous = copy.deepcopy(observation)
    for key in EVENT_FIELDS:
        previous[key] = compact_events(previous[key])
    candidates = [original, previous, _group_observation(original, {}), _group_observation(original, _axis(original))]
    # Measure the representation inside the SFT string, including JSON escaping.
    result = min(candidates, key=lambda item: _size(dumps(item)))
    if dumps(expand_observation(result)) != dumps(original):
        raise ValueError("Lossless verification failed. No merged events can be exported")
    return result


def transform_samples(samples, *, restore=False):
    result = copy.deepcopy(samples)
    for sample in result:
        if len(sample["history"]) < 3:
            continue
        text = sample["history"][2][1]
        prefix, suffix = "<information>", "</information>"
        if not text.startswith(prefix) or not text.endswith(suffix):
            raise ValueError("The track observation must use information tags")
        value = loads(text[len(prefix):-len(suffix)])
        converted = expand_observation(value) if restore else compact_observation(value)
        if dumps(value) != dumps(converted):
            sample["history"][2][1] = prefix + dumps(converted) + suffix
    return result


def compact_samples(samples):
    result = transform_samples(samples)
    if dumps(transform_samples(result, restore=True)) != dumps(samples):
        raise ValueError("Lossless verification failed. No SFT samples can be exported")
    return result
