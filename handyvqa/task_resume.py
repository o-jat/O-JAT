"""Resume verified task checkpoints without repeating native vision computations."""
from pathlib import Path
import subprocess

from task_data import digest, read
from task_devices import without_device_settings, stage_environment


def checkpoint_configuration(cfg):
    """Retry and judge settings do not change saved teacher evidence.

    Judge requests have their own cache keys. Retry contexts record reuse mode.
    """
    result = without_device_settings(cfg)
    if "distillation" in result:
        result["distillation"] = dict(result["distillation"])
        result["distillation"].pop("max_full_retries", None)
        result["distillation"].pop("max_corrective_retries", None)
        result["distillation"].pop("judge_model", None)
    return result


def resolve_run(cfg, model, endpoint, saved=None, *, saved_runtime=None, expected_runtime=None):
    """Check run settings, not source code. Retain existing sample identifiers."""
    payload = {"config": checkpoint_configuration(cfg), "model": model, "endpoint": endpoint}
    current = digest(payload)
    if saved is None:
        return {"signature": current, "input_signature": current}
    if "input_signature" in saved:
        if saved["input_signature"] != current:
            raise ValueError("Run configuration or model changed. Use a new output directory")
    elif (saved_runtime is None or expected_runtime is None
          or checkpoint_configuration(saved_runtime) != checkpoint_configuration(expected_runtime)
          or saved.get("model") != model or saved.get("api") != cfg["distillation"]["api"]):
        raise ValueError("The saved configuration does not match. Use a new output directory")
    # Legacy signatures are opaque batch identifiers. Never compare them with code hashes.
    result = {key: value for key, value in saved.items()
              if key not in {"source_hashes", "implementation_sources", "implementation_signature", "compatibility_fix"}}
    return {**result, "input_signature": current}


def prediction_files(directory, names, frame_count, *, semantic=False):
    """Return True only when every expected instance covers every source frame."""
    directory = Path(directory)
    if not names or {p.name for p in directory.glob("*.json")} != set(names):
        return False
    frames = {str(i) for i in range(frame_count)}
    try:
        for name in names:
            value = read(directory / name)
            for field in ("prediction", "supix_masks"):
                data = value.get(field)
                if not isinstance(data, dict) or set(data) != frames:
                    return False
                if any(not isinstance(item, dict) for item in data.values()):
                    return False
            if semantic and (not isinstance(value.get("obj_info"), dict) or not value["obj_info"]
                             or not isinstance(value.get("state_change_events"), list)):
                return False
    except (OSError, ValueError, TypeError):
        return False
    return True


def tracking_checkpoint(output, qid, first, model, *, sampling=None):
    """Inspect persisted artifacts without calling a worker or changing a file."""
    work = Path(output) / "work"
    config_path = work / "configs" / f"custom_{qid}.yaml"
    if not config_path.is_file():
        return None
    import yaml
    from PIL import Image
    native_config = yaml.safe_load(config_path.read_text())
    custom = native_config["datasets"]["custom"]
    pred_root = work / "_pred_out"
    if Path(native_config["paths"]["outdir"]).resolve() != pred_root.resolve():
        raise ValueError("The saved tracking config refers to a different output directory")
    image_dir = Path(custom["image_dir"]) / qid
    expected_frames = sampling["frames_dir"] if sampling else first["frames_dir"]
    if image_dir.resolve() != Path(expected_frames).resolve():
        raise ValueError("The saved tracking config refers to different frames")
    files = list(image_dir.glob(custom["image_format"]))
    count = len(sampling["source_frame_indices"] if sampling else first["source_frame_indices"])
    if count == 0 or len(files) != count:
        raise ValueError("The saved frame count does not match the tracking sequence")
    expected_fps = sampling["native_fps"] if sampling else first["recommended_fps"]
    if custom["fps"] != expected_fps:
        raise ValueError("The saved tracking FPS does not match the tracking sequence")
    saved_sampling = native_config.get("task_sampling")
    if sampling is not None:
        if sorted(p.name for p in files) != sampling["frame_names"]:
            raise ValueError("The saved tracking filenames do not match the frame mapping")
        if saved_sampling != sampling and (saved_sampling is not None or sampling["tracking_frame_stride"] != 1):
            raise ValueError("The saved tracking configuration uses a different frame mapping")
    elif saved_sampling is not None:
        raise ValueError("The saved tracking configuration requires its frame mapping")
    with Image.open(first["mask_path"]) as mask:
        if mask.mode != "P":
            raise ValueError("The saved mask must use palette mode")
        object_ids = {color for _, color in mask.getcolors(mask.width * mask.height)} - {0, 255}
    names = {f"{qid}_{object_id}.json" for object_id in object_ids}
    raw = pred_root / f"custom-{qid}-Ours"
    semantic = pred_root / f"custom-{qid}-Ours_{model.replace('/', '_')}"
    final = pred_root / qid
    for candidate in (final, semantic):
        if prediction_files(candidate, names, count, semantic=True):
            return {"directory": str(candidate), "complete": True, "instances": len(names)}
    if not prediction_files(raw, names, count):
        return None
    # Do not let the native worker silently skip malformed semantic checkpoints.
    for path in semantic.glob("*.json"):
        if path.name not in names:
            raise ValueError("The semantic cache contains an unexpected instance")
        value = read(path)
        if not value.get("obj_info") or not isinstance(value.get("state_change_events"), list):
            raise ValueError(f"The semantic cache is incomplete: {path.name}")
    return {"directory": str(semantic), "complete": False, "instances": len(names),
            "config_path": str(config_path), "pred_name": raw.name,
            "mask_frame_id": sampling["mask_frame_id"] if sampling else first["mask_frame_id"]}


def resume_tracking(root, cfg, output, qid, first, model, *, checkpoint=None, sampling=None):
    checkpoint = checkpoint or tracking_checkpoint(output, qid, first, model, sampling=sampling)
    if checkpoint is None:
        return None
    if not checkpoint["complete"]:
        print(f"[Resume] {qid}: reuse {checkpoint['instances']} native predictions. Continue VLM semantic analysis.", flush=True)
        command = [cfg["distillation"]["tracking_python"], str(Path(root) / "TubeletGraph/vlm/prompt_vlm.py"),
                   "-c", checkpoint["config_path"], "-p", checkpoint["pred_name"],
                   "--mask_frame_id", str(checkpoint["mask_frame_id"]), "--vlm", "openai"]
        result = subprocess.run(command, cwd=str(root), check=False,
                                env=stage_environment(cfg, 'tracking'))
        if result.returncode:
            raise ValueError("Stage 2 semantic analysis failed. Native predictions remain available for resume")
        complete = tracking_checkpoint(output, qid, first, model, sampling=sampling)
        if complete is None or not complete["complete"]:
            raise ValueError("Stage 2 semantic analysis did not produce every expected instance")
        return complete["directory"]
    print(f"[Resume] {qid}: reuse completed Stage 2 semantic predictions.", flush=True)
    return checkpoint["directory"]
