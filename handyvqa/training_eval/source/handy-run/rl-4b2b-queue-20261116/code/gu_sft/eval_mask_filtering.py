"""Filter SAM3 candidates across prompts, then check rasterized instance areas."""
import math

import numpy as np


DEFAULT_FILTER = {
    "cross_prompt_iou": 0.8,
    "min_area_pixels": 100,
    "min_area_fraction": 0.0005,
}


def filter_candidates(masks, records, shape, *, cross_prompt_iou=0.8,
                      min_area_pixels=100, min_area_fraction=0.0005):
    """Return a label image and an audit trail without mutating the candidates.

    Cross-prompt NMS retains the higher-score mask (input order breaks ties).
    Only IoU is used: containment alone must not discard a card inside a hand.
    Retained masks are painted in the original order, matching the old pipeline.
    Area is checked before NMS and after painting; removing a fragment repaints
    from the surviving original masks. Original IDs are preserved for tracing.
    Use IoU=None and both area thresholds=0 for the unfiltered raster baseline.
    """
    if len(masks) != len(records):
        raise ValueError("Candidate masks and records must have equal lengths")
    if len(shape) != 2 or any(int(n) <= 0 for n in shape):
        raise ValueError("Expected a nonempty 2-D image shape")
    if (cross_prompt_iou is not None and
            (isinstance(cross_prompt_iou, bool) or not math.isfinite(cross_prompt_iou)
             or not 0 < cross_prompt_iou <= 1)):
        raise ValueError("cross_prompt_iou must be in (0, 1], or null to disable")
    if type(min_area_pixels) is not int or min_area_pixels < 0:
        raise ValueError("min_area_pixels must be a nonnegative integer")
    if (isinstance(min_area_fraction, bool) or not math.isfinite(min_area_fraction)
            or not 0 <= min_area_fraction <= 1):
        raise ValueError("min_area_fraction must be in [0, 1]")
    minimum = max(1, min_area_pixels, math.ceil(math.prod(shape) * min_area_fraction))
    arrays, audit, ids = [], [], set()
    for mask, record in zip(masks, records):
        array = np.asarray(mask, dtype=bool)
        obj_id = record["id"]
        if type(obj_id) is not int or not 1 <= obj_id <= 254 or obj_id in ids:
            raise ValueError("VOS candidate IDs must be unique integers from 1 to 254")
        if array.shape != tuple(shape):
            raise ValueError("Candidate mask shape differs from the full image")
        if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
            raise ValueError("Each candidate needs its source prompt")
        if not math.isfinite(float(record["score"])):
            raise ValueError("Candidate scores must be finite")
        ids.add(obj_id)
        arrays.append(array)
        audit.append({**record, "raw_pixels": int(array.sum()), "pixels": 0,
                      "status": "pending"})

    accepted = []
    order = sorted(range(len(audit)), key=lambda i: (-float(audit[i]["score"]), i))
    for i in order:
        item = audit[i]
        if item["raw_pixels"] < minimum:
            item.update(status="removed", reason="area_before_composition")
            continue
        duplicate = None
        if cross_prompt_iou is not None:
            for j in accepted:
                if item["prompt"] == audit[j]["prompt"]:
                    continue
                intersection = int(np.count_nonzero(arrays[i] & arrays[j]))
                union = item["raw_pixels"] + audit[j]["raw_pixels"] - intersection
                iou = intersection / union
                if iou >= cross_prompt_iou:
                    duplicate = (j, iou)
                    break
        if duplicate is not None:
            j, iou = duplicate
            item.update(status="removed", reason="cross_prompt_duplicate",
                        duplicate_of=audit[j]["id"], duplicate_iou=iou)
        else:
            accepted.append(i)

    accepted.sort()
    while True:
        labels = np.zeros(shape, dtype=np.uint8)
        for i in accepted:
            labels[arrays[i]] = audit[i]["id"]
        counts = np.bincount(labels.ravel(), minlength=256)
        tiny = [i for i in accepted if counts[audit[i]["id"]] < minimum]
        if not tiny:
            break
        for i in tiny:
            audit[i].update(status="removed", reason="area_after_composition",
                            residual_pixels=int(counts[audit[i]["id"]]))
        accepted = [i for i in accepted if i not in tiny]

    for i in accepted:
        audit[i].update(status="kept", pixels=int(counts[audit[i]["id"]]))
    settings = {"cross_prompt_iou": cross_prompt_iou, "min_area_pixels": min_area_pixels,
                "min_area_fraction": min_area_fraction, "effective_min_area": minimum}
    return labels, {
        "total_objects": len(accepted),
        "objects": [{k: v for k, v in audit[i].items() if k != "status"} for i in accepted],
        "filtering": {"version": 1, "settings": settings, "candidate_count": len(audit),
                      "kept_count": len(accepted), "candidates": audit},
    }
