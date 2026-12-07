#!/usr/bin/env python3
"""Run native O-VAD vision stages with HanDyVQA task instructions and durable outputs."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from task_data import atomic_text, digest, dumps, file_hash, loads, public, read, validate, write
import task_prompts as prompts
from task_runtime import ask, assert_no_errors
from task_resume import resolve_run, resume_tracking
from task_sampling import add_source_times, prepare_tracking_frames, sampling_settings
from task_devices import configure_devices, device_pair, stage_environment
from task_judge import judge_report

ROOT = Path(__file__).resolve().parent
MAX_CORRECTIVE_RETRIES = 2
REPORT_REUSE_THRESHOLD = 0.7


def load_rows(path, video_root, limit):
    rows, seen = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = loads(line)
        split = row.get("split") or row.get("optional_split") or row.get("org_split")
        if split != "train":
            continue
        qid = row.get("question_id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", qid) or qid in seen:
            raise ValueError(f"Input line {number}: invalid or duplicate question_id")
        seen.add(qid)
        if row.get("question_type") not in {"state", "process", "location", "parts"}:
            raise ValueError(f"Unsupported question_type for {qid}")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Missing question for {qid}")
        options, answers = row.get("options"), row.get("answer_idx")
        if (not isinstance(options, list) or len(options) < 2
                or any(not isinstance(s, str) or not s.strip() for s in options)
                or not isinstance(answers, list) or not answers
                or any(type(i) is not int or not 0 <= i < len(options) for i in answers)):
            raise ValueError(f"Invalid options or accepted answer indices for {qid}")
        video = Path(row.get("video_path") or Path(row["question_type"]) / (qid + ".mp4"))
        if not video.is_absolute():
            video = Path(video_root) / video
        if not video.is_file():
            raise FileNotFoundError(video)
        rows.append({**row, "video_path": str(video.resolve()), "split": "train"})
    if not rows:
        raise ValueError("The input contains no supported training rows")
    return rows if limit is None else rows[:limit]


def configure(cfg):
    configure_devices(cfg)
    model = os.environ.get("TEACHER_MODEL") or cfg["distillation"]["teacher_model"]
    endpoint = os.environ.get("TEACHER_BASE_URL") or os.environ.get("OVAD_VLM_BASE_URL") or ""
    key = os.environ.get("TEACHER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not model:
        raise ValueError("Set TEACHER_MODEL or distillation.teacher_model")
    os.environ["OVAD_VLM_MODEL"] = model
    os.environ["OVAD_VLM_BASE_URL"] = endpoint
    os.environ["OVAD_VLM_BACKBONE"] = "openai"
    if key:
        os.environ["OPENAI_API_KEY"] = key
    os.environ["OVAD_SAM3_CHECKPOINT"] = cfg["distillation"]["sam3_checkpoint"]
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    return model


def preflight(cfg, rows):
    resources = [cfg["distillation"][key] for key in ("sam3_python", "tracking_python", "sam3_checkpoint")]
    resources += [cfg["tubelet"][key]["model_weights"] for key in ("tracker", "prox_tracker")]
    resources += [cfg["entity_seg"]["cropformer"]["config_path"], cfg["entity_seg"]["cropformer"]["opts"][1],
                  cfg["sem_sim"]["config_path"], cfg["sem_sim"]["opts"][1], cfg["sem_sim"]["opts"][3]]
    missing = [str(path) for path in resources if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing model resources: " + ", ".join(missing))
    for kind, imports in (("sam3", "import torch, sam3, openai, cv2, PIL, yaml"),
                          ("tracking", "import torch, sam2, detectron2, openai, cv2, pycocotools, omegaconf")):
        probe = imports + "; print('imports=ok cuda=' + str(torch.cuda.is_available()))"
        if device_pair(cfg) is not None:
            probe += "; assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Selected GPU is unavailable'"
            probe += "; print('device=' + torch.cuda.get_device_name(0))"
        env = stage_environment(cfg, kind)
        proc = subprocess.run([cfg["distillation"][kind + "_python"], "-c", probe],
            check=True, capture_output=True, text=True, env=env)
        print(f"{kind}: {proc.stdout.strip()}")
        if device_pair(cfg) is not None:
            print(f"[GPU] {kind}: CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} (local cuda:0)")
    print(f"Model: {os.environ['OVAD_VLM_MODEL']}. API: {cfg['distillation']['api']}.")
    stride, interval = sampling_settings(cfg["distillation"])
    print(f"Training videos selected: {len(rows)}. Tracking stride: {stride}. VLM interval: {interval} tracking frames.")
    print("Preflight checks local resources only. It makes no VLM requests.")


def runtime_configuration(cfg, output):
    import copy
    runtime = copy.deepcopy(cfg)
    work = output / "work"
    for key, folder in (("intermdir", "_interm_out"), ("outdir", "_pred_out"),
                        ("visdir", "_vis_out"), ("evaldir", "_quant_out")):
        runtime["paths"][key] = str(work / folder)
    custom = runtime["datasets"]["custom"]
    custom.update(data_dir=str(work / "_custom_dataset"), image_dir=str(work / "_custom_dataset/JPEGImages"),
                  anno_dir=str(work / "_custom_dataset/Annotations"), split_dir=str(work / "splits/custom"))
    runtime["vlm"]["openai_model"] = os.environ["OVAD_VLM_MODEL"]
    runtime["vlm"]["base_url"] = os.environ.get("OVAD_VLM_BASE_URL", "")
    return runtime


def runtime_config(cfg, output):
    import yaml
    runtime = runtime_configuration(cfg, output)
    work = output / "work"
    work.mkdir(parents=True, exist_ok=True)
    path = output / "runtime.yaml"
    atomic_text(path, yaml.safe_dump(runtime, sort_keys=False))
    return path, work


def select_output(cfg, requested, model, endpoint):
    """Use separate results when only the two sampling settings change."""
    import copy
    import yaml
    requested = Path(requested).resolve()
    def check(config, directory):
        saved_path = directory / "run.json"
        runtime_path = directory / "runtime.yaml"
        return resolve_run(config, model, endpoint, read(saved_path) if saved_path.exists() else None,
                           saved_runtime=yaml.safe_load(runtime_path.read_text()) if runtime_path.exists() else None,
                           expected_runtime=runtime_configuration(config, directory))
    try:
        check(cfg, requested)
        return requested
    except ValueError:
        runtime_path = requested / "runtime.yaml"
        if not runtime_path.exists():
            raise
        previous = yaml.safe_load(runtime_path.read_text())
        original = copy.deepcopy(cfg)
        for key in ("tracking_frame_stride", "sample_interval"):
            original["distillation"][key] = previous["distillation"][key]
        # Other configuration changes still require an explicit output directory.
        check(original, requested)
    stride, interval = sampling_settings(cfg["distillation"])
    selected = requested / "sampling_runs" / f"stride{stride}_interval{interval}"
    check(cfg, selected)
    return selected


def make_pipeline(cfg, output, config_path, work, verbose):
    import pipeline as native
    native.SEGMENT_ROOT, native.TRACK_ROOT, native.ORCHESTRATOR_ROOT = [output / name for name in ("segment", "track", "orchestrator")]

    class Adapter(native.DatasetAdapter):
        name = "handyvqa"
        tmp_prefix = "ovad_handy_"
        use_best_frame = True

        def unique_stem(self, path):
            return self.question_id

        def nvme_rel(self, path, metadata):
            return Path(), self.unique_stem(path)

    class Pipeline(native.OVADPipeline):
        def _run_subprocess(self, script_path, args_list, description, cwd=None):
            # Keep the two previously configured worker environments.
            python = cfg["distillation"]["tracking_python"] if Path(script_path).name == "quick_run.py" else sys.executable
            stage = 'tracking' if Path(script_path).name == 'quick_run.py' else 'sam3'
            if os.environ.get("OVAD_OOM_MARKER"):
                from eval.oom_audit import run_native
                return run_native([python, script_path, *args_list], cwd, stage_environment(cfg, stage))
            result = subprocess.run([python, script_path, *args_list], cwd=cwd,
                                    env=stage_environment(cfg, stage), check=False)
            return result.returncode == 0

    result = Pipeline(Adapter(), str(config_path), "", output_dir=str(output), verbose=verbose,
                      runner="subprocess", keep_scratch=True,
                      endpoint=(os.environ.get("OVAD_VLM_BASE_URL") or None, os.environ["OVAD_VLM_MODEL"]))
    # Only scratch locations change. Native SAM3/TubeletGraph execution is retained.
    result.project_root = work
    return result


def stage_answer(prompt, stage, row, images, evidence, *, private=False, name=None):
    value = loads(ask(prompt + "\nObserved evidence:\n" + dumps(evidence), images,
                      private=private, name=name or stage))
    return validate(value, stage, len(row["options"]))


def collect_tracking(directory, sampling=None):
    objects, changes, events = [], [], []
    quality = []
    paths = sorted(Path(directory).glob("*.json"))
    if not paths:
        raise ValueError("Native track produced no prediction JSON files")
    for path in paths:
        data = read(path)
        if not data.get("obj_info") or "state_change_events" not in data:
            raise ValueError(f"Native track did not complete semantic analysis: {path.name}")
        info_by_id = {key: add_source_times(public(info), sampling) for key, info in data["obj_info"].items()}
        for info in info_by_id.values():
            if "state_changes" in info:
                info["state_changes"] = [add_source_times(item, sampling) for item in info["state_changes"]]
        objects.append({"instance": path.stem, "obj_info": info_by_id})
        changes.extend(add_source_times(public(item), sampling) for item in data["state_change_events"])
        for obj_id, info in info_by_id.items():
            if info.get("interaction"):
                events.append({"instance": path.stem, "object_idx": obj_id, "interaction": public(info["interaction"])})
        if 'tracking_guard_version' in data:
            skips = []
            for item in data.get('tracking_audit', []):
                item = dict(item)
                if sampling is not None and 'frame_idx' in item:
                    index = item['frame_idx']
                    item.update(source_frame=sampling['source_frame_indices'][index],
                                time_seconds=sampling['timestamps_seconds'][index])
                skips.append(item)
            quality.append({'instance': path.stem, 'skipped_observations': skips,
                            'identities': [{key: info.get(key) for key in
                                ('segment_mask_id', 'segment_entity', 'desc', 'identity_status', 'evidence_status')}
                                for info in info_by_id.values()]})
    result = {"objects": objects, "state_changes": changes, "identified_events": events}
    if quality:
        result['tracking_quality'] = quality
    return result


def grounding_scan_settings(cfg):
    settings = cfg['distillation']
    enabled = settings.get('segment_scan_policy') == 'missing_targets_v1'
    initial = settings.get('segment_initial_scan_frames', 5)
    extra = settings.get('segment_additional_scan_frames', 5) if enabled else 0
    if type(initial) is not int or initial < 1 or type(extra) is not int or extra < 0:
        raise ValueError('segment scan counts require positive initial and nonnegative additional integers')
    return initial, extra


def select_grounding(row, frames, objects, narrate, *, attempt=0):
    """Check more frames before declaring that no relevant target is visible."""
    from pipeline import _select_narrate_frames
    evidence = {"recognized_objects": objects, "narrate": narrate}
    images = _select_narrate_frames(frames, max_frames=24 if attempt else 8)
    result = stage_answer(prompts.GROUNDING, "grounding", row, images, evidence)
    if not result["question_relevant_entities"]:
        images = _select_narrate_frames(frames, max_frames=32)
        instruction = (prompts.GROUNDING + "\nCheck these more densely sampled frames independently. "
                       "Earlier recognition and narrate may omit brief events. "
                       "Select only visibly supported objects. Keep an empty list if none are visible.")
        result = stage_answer(instruction, "grounding", row, images,
                              {"previous_grounding": result}, name="grounding_recheck")
    return result


def retry_limit(cfg):
    settings = cfg["distillation"]
    limit = settings.get("max_corrective_retries", settings.get("max_full_retries", MAX_CORRECTIVE_RETRIES))
    if type(limit) is not int or not 0 <= limit <= MAX_CORRECTIVE_RETRIES:
        raise ValueError("max_corrective_retries (legacy max_full_retries) must be an integer from 0 to 2")
    return limit


def distill_one(pipeline, row, cfg, output, signature):
    """Judge only incorrect answers, then select report-only or full correction."""
    import pipeline as native
    limit = retry_limit(cfg)
    output = Path(output)
    roots = {f"{name.upper()}_ROOT": getattr(native, f"{name.upper()}_ROOT", None) for name in ("segment", "track", "orchestrator")}
    attempts = []
    execution_failures = []
    try:
        for attempt in range(limit + 1):
            attempt_output = output if attempt == 0 else output / "corrective_retries" / row["question_id"] / f"attempt_{attempt}"
            reuse_entry = attempts[0]["entry"] if attempt == 1 and attempts[0]["judge"]["score"] > REPORT_REUSE_THRESHOLD else None
            for name in ("segment", "track", "orchestrator"):
                setattr(native, f"{name.upper()}_ROOT", attempt_output / name)
            active_pipeline = pipeline
            if attempt:
                config_path, work = runtime_config(cfg, attempt_output)
                active_pipeline = make_pipeline(cfg, attempt_output, config_path, work,
                                                getattr(pipeline, "verbose", False))
                # Share loaded weights, not image features or output files. Native
                # segmentation still processes every image again in the new run.
                for name in ("_segment_mod", "_sam3_segmenter"):
                    if hasattr(pipeline, name):
                        setattr(active_pipeline, name, getattr(pipeline, name))
            try:
                entry = _distill_attempt(active_pipeline, row, cfg, attempt_output, signature,
                                        attempt=attempt, reuse_entry=reuse_entry)
            except ValueError as exc:
                # A failed corrective segmentation consumes its slot, not the next slot.
                # Infrastructure failures still propagate to the outer failure handler.
                if not attempts or not str(exc).startswith(("empty_segmentation:", "missing_relevant_entities:")):
                    raise
                execution_failures.append({"attempt_index": attempt, "status": "failed",
                                           "error_type": type(exc).__name__, "error": str(exc)})
                write(attempt_output / "samples" / row["question_id"] / "failure.json", execution_failures[-1])
                selected = max(attempts, key=lambda item: item["judge"]["score"])
                selected_entry = {**selected["entry"], "judge_score": selected["judge"]["score"]}
                if attempt == limit:
                    selected_entry["skip_reason"] = "corrective_segment_failed_after_retry_budget"
                write(output / "samples" / row["question_id"] / "corrective_summary.json",
                      {"question_id": row["question_id"], "max_corrective_retries": limit,
                       "attempts": attempts, "execution_failures": execution_failures,
                       "selected_attempt": selected["attempt_index"], "selected_entry": selected_entry,
                       "retry_pending": attempt < limit})
                if attempt == limit:
                    return selected_entry
                print(f"[Retry] {row['question_id']}: corrective segmentation failed. Continue with full correction {attempt + 1}/{limit}.", flush=True)
                continue
            finally:
                if active_pipeline is not pipeline:
                    for name in ("_segment_mod", "_sam3_segmenter"):
                        if hasattr(active_pipeline, name):
                            setattr(pipeline, name, getattr(active_pipeline, name))
            report = read(entry["report_path"])
            correct = report["answer"] in row["answer_idx"]
            judgement = None if correct else judge_report(row, report, cfg, attempt_output / "samples" / row["question_id"])
            # Old reports retain their original acceptance policy. Create an export
            # view only if the new answer-only gate changes the saved status.
            if correct and (report["status"] != "accepted" or report["confidence"] < report["min_confidence"]):
                selected_report = {**report, "status": "accepted", "min_confidence": 0.0,
                                   "acceptance_policy": "answer_match", "source_report_path": entry["report_path"]}
                selected_path = attempt_output / "samples" / row["question_id"] / "accepted_report.json"
                if not selected_path.exists() or read(selected_path) != selected_report:
                    write(selected_path, selected_report)
                entry = {**entry, "report_path": str(selected_path), "status": "accepted"}
            if correct:
                from build_orchestrator_enhance_data import load_bundle
                load_bundle(entry, output)
            attempts.append({"attempt_index": attempt, "status": entry["status"],
                             "answer": report["answer"], "confidence": report["confidence"],
                             "mode": "report_only" if reuse_entry else "full", "judge": judgement,
                             "report_path": entry["report_path"], "entry": entry})
            selected = attempts[-1] if correct else max(attempts, key=lambda item: item["judge"]["score"])
            selected_entry = dict(selected["entry"])
            if not correct and attempt == limit:
                selected_entry.update(skip_reason="incorrect_after_max_corrective_retries",
                                      judge_score=selected["judge"]["score"])
            write(output / "samples" / row["question_id"] / "corrective_summary.json",
                  {"question_id": row["question_id"], "max_corrective_retries": limit, "attempts": attempts,
                   "execution_failures": execution_failures,
                   "selected_attempt": selected["attempt_index"], "selected_entry": selected_entry,
                   "retry_pending": not correct and attempt < limit})
            if correct or attempt == limit:
                return selected_entry
            mode = "orchestrator only (reuse segment/2)" if attempt == 0 and judgement["score"] > REPORT_REUSE_THRESHOLD else "full segment/2/3"
            print(f"[Retry] {row['question_id']}: incorrect answer, judge={judgement['score']}. "
                  f"Correction {attempt + 1}/{limit}: {mode}.", flush=True)
    finally:
        # Native adapters use module-level roots. Do not leak a retry root to the next video.
        for name, value in roots.items():
            if value is None:
                delattr(native, name)
            else:
                setattr(native, name, value)


def collect_responses(output):
    output = Path(output)
    paths = list((output / "samples").glob("*/vlm_responses/*/*.json"))
    paths += list((output / "retries").glob("*/attempt_*/samples/*/vlm_responses/*/*.json"))
    paths += list((output / "corrective_retries").glob("*/attempt_*/samples/*/vlm_responses/*/*.json"))
    return [read(path) for path in sorted(paths) if not path.name.endswith(".error.json")]


def _distill_attempt(pipeline, row, cfg, output, signature, *, attempt=0, reuse_entry=None):
    from pipeline import _select_narrate_frames
    qid = row["question_id"]
    pipeline.adapter.question_id = qid
    sample_dir = output / "samples" / qid
    first_path, second_path = output / "segment" / (qid + ".json"), output / "track" / (qid + ".json")
    report_path = output / "orchestrator" / (qid + "_report.json")
    video_hash = file_hash(row["video_path"])
    sample_signature = digest({"run": signature, "row": row, "video_sha256": video_hash})
    if attempt:
        sample_signature = digest({"sample": sample_signature, "attempt_index": attempt,
                                   "policy": "judge_on_mismatch_v1", "reuse_entry": reuse_entry})
    context = {"row": row, "sample_dir": str(sample_dir), "api": cfg["distillation"]["api"],
               "max_output_tokens": cfg["distillation"]["max_output_tokens"], "run_signature": sample_signature}
    if attempt:
        context.update(attempt_index=attempt, label_hint_all_stages=True,
                       corrective_policy="judge_on_mismatch_v1", retry_mode="report_only" if reuse_entry else "full")
    context_path = sample_dir / "context.private.json"
    if context_path.exists() and read(context_path) != context:
        raise ValueError("Sample inputs changed. Use a new output directory")
    write(context_path, context)
    os.environ["OVAD_TASK_CONTEXT"] = str(context_path)
    os.environ.pop("OVAD_FRAME_MAP", None)
    os.environ["OVAD_SAMPLE_INTERVAL"] = str(cfg["distillation"]["sample_interval"])
    entry = {**row, "obj_path": str(output / "segment" / (qid + "_mask") / "obj.json"),
             "segment_path": str(first_path), "track_path": str(second_path), "report_path": str(report_path),
             "attempt_index": attempt}
    if report_path.exists():
        report = read(report_path)
        if report["run_signature"] != sample_signature:
            raise ValueError("Saved report configuration changed. Use a new output directory")
        if report["status"] in {"accepted", "review_required"}:
            if report["status"] == "accepted":
                from build_orchestrator_enhance_data import load_bundle
                load_bundle(entry, output)
            print(f"[Resume] {qid}: read existing {report['status']} report. No VLM calls.", flush=True)
            return {**entry, "status": report["status"]}

    if reuse_entry:
        source_report = read(reuse_entry["report_path"])
        source_first, source_second = read(reuse_entry["segment_path"]), read(reuse_entry["track_path"])
        if any(stage.get("question_id") != qid or stage.get("run_signature") != source_report["run_signature"]
               for stage in (source_first, source_second)):
            raise ValueError("Reused stages belong to different samples or runs")
        if (source_first["narrate"] != source_report["narrate"] or source_first["grounding"] != source_report["grounding"]
                or any(source_second[key] != source_report[key]
                       for key in ("structured_state", "state_changes", "identified_events"))):
            raise ValueError("Reused stage evidence and its report disagree")
        for key, path in (("segment_path", first_path), ("track_path", second_path)):
            source = read(reuse_entry[key])
            reused = {**source, "run_signature": sample_signature,
                      "reused_from": {"path": reuse_entry[key], "run_signature": source["run_signature"]}}
            if path.exists() and read(path) != reused:
                raise ValueError("Reused stage snapshot does not match its source")
            if not path.exists():
                write(path, reused)
        objects = read(reuse_entry["obj_path"])
        if Path(entry["obj_path"]).exists() and read(entry["obj_path"]) != objects:
            raise ValueError("Reused objects do not match their source")
        if not Path(entry["obj_path"]).exists():
            write(entry["obj_path"], objects)

    os.environ["OVAD_TASK_STAGE"] = "segment"
    if first_path.exists():
        first = read(first_path)
        if first["run_signature"] != sample_signature:
            raise ValueError("segment configuration changed. Use a new output directory")
        frames_dir, mask, anchor = first["frames_dir"], first["mask_path"], first["mask_frame_id"]
        if not Path(frames_dir).is_dir() or not Path(mask).is_file():
            raise ValueError("segment files are missing. Use a new output directory")
        print(f"[Resume] {qid}: reuse completed segment.", flush=True)
    else:
        grounding = None
        def select_relevant_entities(frames, objects, narrate):
            nonlocal grounding
            grounding = select_grounding(row, frames, objects, narrate, attempt=attempt)
            return grounding["question_relevant_entities"]

        relevant_only = cfg["distillation"].get("segment_target_policy") == "question_relevant_v1"
        selection_args = {"grounding_selector": select_relevant_entities} if relevant_only else {}
        initial_scan, extra_scan = grounding_scan_settings(cfg)
        if cfg['distillation'].get('segment_scan_policy') == 'missing_targets_v1':
            selection_args.update(num_scan_frames=initial_scan, additional_scan_frames=extra_scan)
        native_frames, mask, ok, indices, narrate, fps, anchor = pipeline.segment_object_grounding(
            row["video_path"], {}, **selection_args)
        if not ok or not narrate or fps is None:
            if getattr(pipeline, 'last_segment_failure', None) == 'missing_relevant_entities':
                raise ValueError('missing_relevant_entities: segment found no visible relevant target after rechecking')
            if getattr(pipeline, 'last_segment_failure', None) == 'empty_segmentation':
                raise ValueError('empty_segmentation: segment found no valid mask after its scan budget')
            raise ValueError("Native segment failed or produced no narrate")
        assert_no_errors(sample_dir)
        frames_dir = str(output / "work" / "frames" / qid)
        shutil.copytree(native_frames, frames_dir, dirs_exist_ok=True)
        # Keep native scratch intact. Only task-owned copies are used for later stages.
        images = _select_narrate_frames(frames_dir)
        objects = read(entry["obj_path"])
        if relevant_only and grounding is None:
            raise ValueError("segment did not select question-relevant entities before segmentation")
        if grounding is None:
            grounding = stage_answer(prompts.GROUNDING, "grounding", row, images,
                                     {"recognized_objects": objects, "narrate": narrate})
        first = {"question_id": qid, "run_signature": sample_signature, "recognized_objects": objects,
                 "narrate": narrate, "recommended_fps": fps, "grounding": grounding,
                 "frames_dir": frames_dir, "mask_path": mask, "mask_frame_id": anchor,
                 "source_frame_indices": indices, "num_recognition_frames": 1, "num_mask_scan_frames": 5}
        if relevant_only:
            selection = read(Path(mask).parent / "segmentation_metadata.json")
            first.update(tracking_targets=selection["tracking_targets"],
                         unresolved_entities=selection["unresolved_entities"])
            first['mask_scan_audit'] = selection.get('scan_audit', [])
            first['num_mask_scan_frames'] = len(selection.get('scan_frame_indices', [])) or initial_scan
        write(first_path, first)

    images = _select_narrate_frames(frames_dir, max_frames=24) if attempt else _select_narrate_frames(frames_dir)
    import cv2
    cap = cv2.VideoCapture(row["video_path"])
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if source_fps <= 0:
        raise ValueError("The video has no valid source frame rate")
    os.environ["OVAD_SOURCE_FPS"] = str(source_fps)
    os.environ["OVAD_TASK_STAGE"] = "track"
    os.environ['OVAD_SEGMENT_METADATA'] = str(Path(first['mask_path']).parent / 'segmentation_metadata.json')
    if second_path.exists():
        second = read(second_path)
        if second["run_signature"] != sample_signature:
            raise ValueError("track configuration changed. Use a new output directory")
        print(f"[Resume] {qid}: reuse completed track summary.", flush=True)
    else:
        sampling, sampling_path = prepare_tracking_frames(output, qid, first, cfg["distillation"], source_fps)
        os.environ["OVAD_FRAME_MAP"] = str(sampling_path)
        print(f"[Sampling] {qid}: {sampling['source_frame_count']} source frames -> "
              f"{len(sampling['frame_names'])} tracking frames. "
              f"Mask index: {anchor} -> {sampling['mask_frame_id']}. "
              f"VLM interval: {sampling['sample_interval']} tracking frames.", flush=True)
        pred_dir = resume_tracking(ROOT, cfg, output, qid, first, os.environ.get("OVAD_VLM_MODEL", ""),
                                   sampling=sampling)
        if pred_dir is None:
            _, pred_dir, _, _, ok = pipeline.track_tracking(row["video_path"], sampling["frames_dir"], mask,
                fps=sampling["native_fps"], mask_frame_id=sampling["mask_frame_id"])
            if not ok:
                raise ValueError("Native track failed. Inspect the tracking log")
        assert_no_errors(sample_dir)
        evidence = collect_tracking(pred_dir, sampling)
        durable = output / "track" / qid / "native"
        shutil.copytree(pred_dir, durable, dirs_exist_ok=True)
        state_prompt = prompts.STATE
        if 'tracking_quality' in evidence:
            state_prompt += prompts.TRACKING_QUALITY_RULES
        state = stage_answer(state_prompt, "state", row, images,
                             {"grounding": first["grounding"], **evidence})
        second = {"question_id": qid, "run_signature": sample_signature, **evidence,
                  "structured_state": state, "native_predictions": str(durable),
                  "tracking_frame_stride": sampling["tracking_frame_stride"], "source_fps": source_fps,
                  "frame_mapping": sampling, "frame_index_space": "tracking",
                  "sample_interval": cfg["distillation"]["sample_interval"]}
        write(second_path, second)

    os.environ["OVAD_TASK_STAGE"] = "orchestrator"
    evidence = {"grounding": first["grounding"], "narrate": first["narrate"],
                **{key: second[key] for key in ("structured_state", "state_changes", "identified_events")}}
    report_prompt = prompts.REPORT
    if 'tracking_quality' in second:
        evidence['tracking_quality'] = second['tracking_quality']
        report_prompt += prompts.TRACKING_QUALITY_RULES
    final = stage_answer(report_prompt, "report", row, images, evidence, name="report_draft")
    selected_call = "report_draft"
    assert_no_errors(sample_dir)
    calls = sorted((sample_dir / "vlm_responses" / "orchestrator").glob(selected_call + "_*.json"))
    if len(calls) != 1:
        raise ValueError("Expected exactly one selected final response")
    final_response = read(calls[0])["response"]
    accepted = final["answer"] in row["answer_idx"]
    status = "accepted" if accepted else "review_required"
    report = {"question_id": qid, "question": row["question"], "options": row["options"],
              "video_path": row["video_path"], "video_sha256": video_hash, "run_signature": sample_signature, "status": status,
              **evidence, **final, "final_response": final_response, "system": prompts.SYSTEM_PROMPT,
              # This flag records a corrective attempt, not whether its answer passed.
              "attempt_index": attempt, "label_hint_all_stages": attempt > 0, "corrected": attempt > 0,
              "min_confidence": 0.0, "acceptance_policy": "answer_match",
              "retry_mode": "report_only" if reuse_entry else "full"}
    if attempt == 0:
        report["draft_without_direct_hint"] = final
    write(report_path, report)
    return {**entry, "status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--video-root", default=str(ROOT / "data/handyvqa/videos"))
    parser.add_argument("--output", required=True)
    parser.add_argument("-c", "--config", default=str(ROOT / "configs/handyvqa.yaml"))
    parser.add_argument("--limit", type=int, help="Total selected videos, including completed samples")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    settings = cfg["distillation"]
    retry_limit(cfg)
    grounding_scan_settings(cfg)
    sampling_settings(settings)
    if settings["api"] not in {"responses", "chat"}:
        raise ValueError("distillation.api must be responses or chat")
    if type(settings["min_confidence"]) not in (int, float) or not 0 <= settings["min_confidence"] <= 1:
        raise ValueError("min_confidence must be a finite number from 0 to 1")
    model = configure(cfg)
    rows = load_rows(args.questions, args.video_root, args.limit)
    preflight(cfg, rows)
    if args.preflight:
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("No API key. Run through run_handyvqa.sh or load the existing .env")
    if Path(sys.executable).absolute() != Path(cfg["distillation"]["sam3_python"]).absolute():
        raise ValueError("Run the driver with distillation.sam3_python or run_handyvqa.sh")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = open(output / ".run.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another process owns this output directory") from None
    output = select_output(cfg, output, model, os.environ.get("OVAD_VLM_BASE_URL"))
    output.mkdir(parents=True, exist_ok=True)
    # Also protect a variant when another command addresses its path directly.
    variant_lock = open(output / ".variant.lock", "a")
    try:
        fcntl.flock(variant_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another process owns this sampling output directory") from None
    print(f"[Output] {output}", flush=True)
    run_path = output / "run.json"
    saved_runtime_path = output / "runtime.yaml"
    saved_runtime = yaml.safe_load(saved_runtime_path.read_text()) if saved_runtime_path.exists() else None
    record = resolve_run(cfg, model, os.environ.get("OVAD_VLM_BASE_URL"),
                         read(run_path) if run_path.exists() else None,
                         saved_runtime=saved_runtime, expected_runtime=runtime_configuration(cfg, output))
    signature = record["signature"]
    write(run_path, {**record, "model": model, "api": cfg["distillation"]["api"],
                     "tracking_frame_stride": settings["tracking_frame_stride"], "system": prompts.SYSTEM_PROMPT})
    config_path, work = runtime_config(cfg, output)
    pipeline = make_pipeline(cfg, output, config_path, work, args.verbose)
    index_path = output / "build_input.jsonl"
    entries = {}
    if index_path.exists():
        entries = {entry["question_id"]: entry for entry in
                   (loads(line) for line in index_path.read_text().splitlines() if line.strip())}
    failed = 0
    for row in rows:
        qid = row["question_id"]
        print(f"Processing {qid}", flush=True)
        try:
            entry = distill_one(pipeline, row, cfg, output, signature)
        except Exception as exc:
            failed += 1
            entry = {**row, "status": "failed", "error": str(exc), "error_type": type(exc).__name__}
            write(output / "samples" / qid / "failure.json", entry)
        entries[qid] = entry
        atomic_text(index_path, "".join(dumps(item) + "\n" for item in entries.values()))
        atomic_text(output / "skipped_samples.jsonl", "".join(dumps(item) + "\n" for item in entries.values()
                    if item.get("skip_reason") == "incorrect_after_max_corrective_retries"))
        responses = collect_responses(output)
        write(output / "vlm_responses.json", responses)
        print(f"{qid}: {entry['status']}", flush=True)
    print(dumps({"selected": len(rows), "accepted_total": sum(e["status"] == "accepted" for e in entries.values()),
                 "failed_this_run": failed, "build_input": str(index_path)}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
