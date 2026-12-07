"""One fresh, label-blind native O-VAD grounding/tracking/state/answer attempt."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys


def public_row(item):
    return {k: item[k] for k in ('question_id', 'question', 'options')}


def install_label_guard():
    """Fail closed on accidental reads of benchmark keys in the worker tree."""
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0]))
            if path.name in {'test.jsonl', 'validation.jsonl', 'labels.json', 'test_prompts.jsonl'}:
                raise PermissionError('Blind inference cannot open labeled benchmark files')
    sys.addaudithook(audit)


def execute(item, cfg, output):
    import cv2
    import torch
    import task_prompts as prompts
    from distill_handyvqa import (runtime_config, make_pipeline, select_grounding,
                                  collect_tracking, stage_answer, grounding_scan_settings)
    from task_data import read, write, file_hash
    from task_runtime import assert_no_errors
    from task_sampling import prepare_tracking_frames
    from pipeline import _select_narrate_frames

    row = public_row(item)
    context = output / 'context.json'
    write(context, dict(row=row, sample_dir=str(output), evaluation=True, api='chat',
                        max_output_tokens=cfg['distillation']['max_output_tokens']))
    os.environ.update(OVAD_TASK_CONTEXT=str(context), OVAD_BLIND_REQUIRED='1', OVAD_TASK_STAGE='segment',
                      OVAD_SAMPLE_INTERVAL=str(cfg['distillation']['sample_interval']))
    os.environ.pop('OVAD_FRAME_MAP', None)
    if file_hash(item['input']) != item['video_sha256']:
        raise ValueError('Clip hash changed')
    config, work = runtime_config(cfg, output)
    pipe = make_pipeline(cfg, output, config, work, verbose=True)
    pipe.adapter.question_id = row['question_id']
    grounding = None

    def targets(frames, objects, narrate):
        nonlocal grounding
        grounding = select_grounding(row, frames, objects, narrate)
        return grounding['question_relevant_entities']

    initial, extra = grounding_scan_settings(cfg)
    frames, mask, ok, indices, narrate, fps, anchor = pipe.segment_object_grounding(
        item['input'], {}, grounding_selector=targets,
        num_scan_frames=initial, additional_scan_frames=extra)
    if not ok or grounding is None or not narrate:
        assert_no_errors(output)
        raise RuntimeError('segment failed: ' + str(pipe.last_segment_failure))
    assert_no_errors(output)
    # Preserve decoded images alongside masks and tracking artifacts for audit.
    import shutil
    durable = output / 'frames'
    shutil.copytree(frames, durable)
    first = dict(frames_dir=str(durable), source_frame_indices=indices, mask_frame_id=anchor,
                 mask_path=mask, recommended_fps=fps, grounding=grounding, narrate=narrate)
    write(output / 'grounding.json', first)
    # segment is complete. Release SAM3 before the separate SAM2/CropFormer processes.
    pipe._sam3_segmenter = None
    gc.collect()
    torch.cuda.empty_cache()
    cap = cv2.VideoCapture(item['input'])
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    sampling, sampling_path = prepare_tracking_frames(output, row['question_id'], first,
                                                      cfg['distillation'], source_fps)
    os.environ.update(OVAD_TASK_STAGE='track', OVAD_FRAME_MAP=str(sampling_path),
                      OVAD_SOURCE_FPS=str(source_fps),
                      OVAD_SEGMENT_METADATA=str(Path(mask).parent / 'segmentation_metadata.json'))
    _, pred, _, _, ok = pipe.track_tracking(item['input'], sampling['frames_dir'], mask,
                                             sampling['native_fps'], sampling['mask_frame_id'])
    if not ok:
        assert_no_errors(output)
        raise RuntimeError('Native track failed; see worker.log')
    assert_no_errors(output)
    evidence = collect_tracking(pred, sampling)
    images = _select_narrate_frames(durable)
    state = stage_answer(prompts.STATE + prompts.TRACKING_QUALITY_RULES, 'state', row, images,
                         dict(grounding=grounding, **evidence))
    write(output / 'tracking.json', dict(**evidence, structured_state=state, frame_mapping=sampling))
    os.environ['OVAD_TASK_STAGE'] = 'orchestrator'
    final_evidence = dict(grounding=grounding, narrate=narrate, structured_state=state,
                         **{k: evidence[k] for k in ('state_changes', 'identified_events')})
    final_evidence['tracking_quality'] = evidence.get('tracking_quality', [])
    answer = stage_answer(prompts.REPORT + prompts.TRACKING_QUALITY_RULES, 'report', row, images,
                          final_evidence, name='final_answer')
    assert_no_errors(output)
    # Every canonical model request must have traversed the blind boundary.
    calls = list((output / 'vlm_responses').glob('*/*.json'))
    for path in calls:
        call = read(path)
        if (call.get('private_supervision_used') is not False
                or call.get('model') != os.environ['OVAD_VLM_MODEL']
                or call.get('question_id') != row['question_id']):
            raise ValueError('Model-call audit failed: ' + str(path))
    final_calls = list((output / 'vlm_responses/orchestrator').glob('final_answer_*.json'))
    if len(final_calls) != 1:
        raise ValueError('Expected exactly one final answer call')
    raw = read(final_calls[0])['response']
    write(output / 'result.json', dict(status='answered' if answer['answer'] is not None else 'abstained',
        **answer, response=raw, native_tracking_completed=True, model_calls=len(calls),
        private_supervision_used=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--item', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    install_label_guard()
    sys.path.insert(0, args.source)
    import yaml
    item = json.loads(Path(args.item).read_text())
    allowed = {'question_id', 'question_type', 'video_id', 'input', 'question', 'options', 'video_sha256'}
    if set(item) != allowed:
        raise ValueError('Worker item has unexpected fields')
    output = Path(args.output)
    output.mkdir(exist_ok=False)
    # Native temporary frames are also unique to this attempt and retained here.
    tmp = output / 'tmp'
    tmp.mkdir()
    import tempfile
    tempfile.tempdir = str(tmp)
    execute(item, yaml.safe_load(Path(args.config).read_text()), output)


if __name__ == '__main__':
    main()
