"""Validate masks and bind semantic requests to segment instance labels."""
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils


def valid_rle_counts(counts, pixels):
    """Check run lengths before the native decoder reads the compressed data."""
    if isinstance(counts, list):
        return all(type(x) is int and x >= 0 for x in counts) and sum(counts) == pixels
    if isinstance(counts, bytes):
        counts = counts.decode('ascii')
    if not isinstance(counts, str) or not counts:
        return False
    runs, position = [], 0
    while position < len(counts):
        value = shift = 0
        while True:
            if position >= len(counts) or shift >= 65:
                return False
            code = ord(counts[position]) - 48
            position += 1
            if not 0 <= code <= 63:
                return False
            value |= (code & 31) << shift
            shift += 5
            if not code & 32:
                if code & 16:
                    value |= -1 << shift
                break
        if len(runs) > 2:
            value += runs[-2]
        if not 0 <= value <= pixels:
            return False
        runs.append(value)
    return sum(runs) == pixels


def decode_mask(mask, image_shape):
    """Return a nonempty binary mask, or a specific rejection reason."""
    if mask is None:
        return None, "missing_mask"
    try:
        if isinstance(mask, dict):
            size = mask.get("size")
            if not isinstance(size, (list, tuple)) or len(size) != 2:
                return None, "invalid_mask_encoding"
            if tuple(size) != tuple(image_shape[:2]):
                return None, "mask_shape_mismatch"
            if not valid_rle_counts(mask.get('counts'), int(size[0]) * int(size[1])):
                return None, "invalid_mask_encoding"
            if isinstance(mask['counts'], list):
                mask = mask_utils.frPyObjects(mask, int(size[0]), int(size[1]))
            value = mask_utils.decode(mask)
        else:
            value = np.asarray(mask)
        if value.ndim != 2 or value.shape != tuple(image_shape[:2]):
            return None, "mask_shape_mismatch"
        if not np.isfinite(value).all():
            return None, "invalid_mask_encoding"
        value = value.astype(bool)
    except (ValueError, TypeError, KeyError, OverflowError):
        return None, "invalid_mask_encoding"
    if not value.any():
        return None, "empty_mask"
    return value, None


def checked_mask(mask, image, audit, *, operation, frame_idx, object_idx):
    value, reason = decode_mask(mask, image.shape)
    if reason:
        audit.append({"operation": operation, "frame_idx": int(frame_idx),
                      "object_idx": str(object_idx), "reason": reason})
        print(f"[Mask guard] {operation}: frame={frame_idx} object={object_idx} reason={reason}", flush=True)
    return value


def segment_identity(instance_name, metadata_path):
    if not metadata_path:
        raise ValueError("The grounded identity policy requires segment metadata")
    mask_id = int(instance_name.rsplit("_", 1)[1])
    metadata = json.loads(Path(metadata_path).read_text())
    matches = [x for x in metadata["tracking_targets"] if x["mask_id"] == mask_id]
    if len(matches) != 1 or not matches[0].get("entity"):
        raise ValueError(f"Missing or duplicate segment identity for {instance_name}")
    return {"instance_id": instance_name, "segment_mask_id": mask_id,
            "segment_entity": matches[0]["entity"]}


def identity_instructions(identity, color, previous=None):
    text = "\nInstance reference data:\n" + json.dumps({**identity, "highlight_color": color}) + "\n"
    text += (
        f"Describe the object inside the {color} contour.\n"
        "The contour defines the target region. The whole image supplies context only.\n"
        "Do not replace the marked object with an object that it holds or touches.\n"
        "If the contour marks a hand, describe the hand. Do not name the held object as OBJECT.\n"
        "If the contour marks a table, describe the table. Objects on the table are separate objects.\n"
        "The segment entity is a reference label, not proof. Check it against the marked region.\n"
        "Do not infer the identity from the question or the expected action.\n"
        "Add these two labels to the requested result:\n"
        "IDENTITY_STATUS: [consistent/conflict/uncertain]\n"
        "IDENTITY_REASON: [short explanation based on the marked region]\n"
        "Use consistent when the visible object agrees with the reference label. Equivalent names are permitted.\n"
        "Use conflict when the marked region clearly contains a different object. Describe that visible object without changing the reference.\n"
        "Use uncertain when the marked region does not permit identification.\n"
    )
    if previous is not None:
        text += (
            "This is the final identity check. The previous result is unverified reference data:\n"
            + json.dumps(previous) + "\n"
            "Check the contour again. Do not accept the previous description without visual support.\n"
        )
    return text


def parse_identity_response(response):
    value = {}
    for line in response.splitlines():
        if line.strip():
            key, sep, item = line.partition(":")
            if not sep or key.strip() in value:
                raise ValueError("Invalid identity response labels")
            value[key.strip()] = item.strip()
    required = {"OBJECT", "STATE", "MATERIAL", "BBOX", "IDENTITY_STATUS", "IDENTITY_REASON"}
    if set(value) != required or any(not value[k] for k in required):
        raise ValueError("Identity response requires six nonempty labels")
    value["IDENTITY_STATUS"] = value["IDENTITY_STATUS"].lower()
    if value["IDENTITY_STATUS"] not in {"consistent", "conflict", "uncertain"}:
        raise ValueError("Invalid identity status")
    return value


def identify_with_review(identify, base_prompt, marked_image, identity, color):
    """Call a supplied VLM function at most twice. Do not use text equality."""
    checks = []
    for _ in range(2):
        prompt = base_prompt + identity_instructions(identity, color, checks[-1] if checks else None)
        result = parse_identity_response(identify(prompt, marked_image))
        checks.append(result)
        if result["IDENTITY_STATUS"] == "consistent":
            break
    accepted = checks[-1]["IDENTITY_STATUS"] == "consistent"
    result = checks[-1]
    return {**identity, "desc": result["OBJECT"] if accepted else "unknown",
            "initial_state": result["STATE"] if accepted else "unknown",
            "material": result["MATERIAL"] if accepted else "unknown",
            "identity_status": result["IDENTITY_STATUS"], "identity_checks": checks,
            "evidence_status": "usable" if accepted else "insufficient_identity"}
