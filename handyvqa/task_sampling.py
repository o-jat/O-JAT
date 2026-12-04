"""Map YAML sampling settings to tracking images and source-video times."""
import copy
import math
import os
from pathlib import Path
import shutil

from task_data import file_hash, read, write


def sampling_settings(settings):
    values = tuple(settings.get(key, default) for key, default in
                   (("tracking_frame_stride", 1), ("sample_interval", 10)))
    for key, value in zip(("tracking_frame_stride", "sample_interval"), values):
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    return values


def select_positions(count, stride, anchor):
    if type(count) is not int or count < 1:
        raise ValueError("The source frame sequence is empty")
    if type(stride) is not int or stride < 1:
        raise ValueError("tracking_frame_stride must be a positive integer")
    if type(anchor) is not int or not 0 <= anchor < count:
        raise ValueError("The mask frame index is outside the source frame sequence")
    return sorted(set(range(0, count, stride)) | {anchor, count - 1})


def prepare_tracking_frames(output, qid, first, settings, source_fps):
    """Preserve Stage 1 images. Create a separate, contiguous tracking sequence."""
    stride, interval = sampling_settings(settings)
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("The source FPS must be finite and positive")
    source = Path(first["frames_dir"]).resolve()
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    indices = first["source_frame_indices"]
    if (len(files) != len(indices) or not indices
            or any(type(i) is not int or i < 0 for i in indices)
            or any(a >= b for a, b in zip(indices, indices[1:]))):
        raise ValueError("Stage 1 images do not match the source frame indices")
    if len({p.suffix for p in files}) != 1:
        raise ValueError("All tracking images must use the same file extension")
    positions = select_positions(len(files), stride, first["mask_frame_id"])
    selected = [indices[i] for i in positions]
    directory = source if stride == 1 else Path(output).resolve() / "work/tracking_frames" / qid
    names = [files[i].name if stride == 1 else f"{j:07d}{files[i].suffix}"
             for j, i in enumerate(positions)]
    manifest = {
        "version": 1, "tracking_frame_stride": stride, "sample_interval": interval,
        "sample_interval_unit": "tracking_frames", "source_fps": source_fps,
        "nominal_tracking_fps": source_fps / stride,
        "nominal_comparison_seconds": stride * interval / source_fps,
        "source_frames_dir": str(source), "source_frame_count": len(files),
        "frames_dir": str(directory), "frame_names": names,
        "source_frame_indices": selected, "source_positions": positions,
        "timestamps_seconds": [i / source_fps for i in selected],
        "mask_frame_id": positions.index(first["mask_frame_id"]),
        "source_mask_frame_id": indices[first["mask_frame_id"]],
        "mask_sha256": file_hash(first["mask_path"]),
        "frame_sha256": [file_hash(files[i]) for i in positions],
        # Retain the legacy metadata for full-frame checkpoints.
        "native_fps": first["recommended_fps"] if stride == 1 else source_fps / stride,
    }
    path = Path(output) / "work/frame_maps" / (qid + ".json")
    if path.exists() and read(path) != manifest:
        raise ValueError("The saved frame mapping differs from the current images or settings. Use a new output directory")
    if stride != 1:
        directory.mkdir(parents=True, exist_ok=True)
        if any(p.name not in names for p in directory.iterdir()):
            raise ValueError("The tracking directory contains unexpected files. Use a new output directory")
        for position, name, expected_hash in zip(positions, names, manifest["frame_sha256"]):
            destination = directory / name
            if destination.exists():
                if file_hash(destination) != expected_hash:
                    raise ValueError("A tracking image differs from its source image. Use a new output directory")
                continue
            shutil.copy2(files[position], destination)
    write(path, manifest)
    return manifest, path.resolve()


def environment_sampling():
    path = os.environ.get("OVAD_FRAME_MAP")
    return read(path) if path else None


def frame_seconds(index, source_fps, sampling=None):
    if sampling is not None:
        if type(index) is not int or not 0 <= index < len(sampling["timestamps_seconds"]):
            raise ValueError("The tracking frame index is outside the saved frame mapping")
        return sampling["timestamps_seconds"][index]
    return index / source_fps


def add_source_times(value, sampling):
    """Keep native indices. Add source indices and times to event observations."""
    result = copy.deepcopy(value)
    if sampling is None:
        return result
    for field, source_field, time_field in (
            ("start_frame", "start_source_frame", "start_time_seconds"),
            ("end_frame", "end_source_frame", "end_time_seconds"),
            ("analysis_frame_idx", "analysis_source_frame", "analysis_time_seconds"),
            ("object_start_frame_idx", "object_start_source_frame", "object_start_time_seconds")):
        if field in result:
            index = result[field]
            result[time_field] = frame_seconds(index, sampling["source_fps"], sampling)
            result[source_field] = sampling["source_frame_indices"][index]
    return result
