#!/usr/bin/env python3
"""Judge arbitrary saved reports with the exact 1–5 video rubric and sampled frames."""
import argparse
import base64
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.llm_judge import load_by_id, prepare_inputs
from task_data import digest, dumps, file_hash, loads, read, write

SCORES = ('answer_score', 'object_identification', 'temporal_tracking', 'faithfulness',
          'completeness', 'coherent_reasoning', 'final_rate')


def validate(value):
    if not isinstance(value, dict) or set(value) != set(SCORES) | {'reason'}:
        raise ValueError('Expected exactly seven ratings and reason')
    if any(type(value[k]) is not int or not 1 <= value[k] <= 5 for k in SCORES):
        raise ValueError('Ratings must be integers from 1 to 5')
    if not isinstance(value['reason'], str) or not value['reason'].strip():
        raise ValueError('Missing reason')
    return value


def sample_frames(video, directory, hz=4):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError(f'Invalid video: {video}')
        indices = sorted(set([round(i*fps/hz) for i in range(int((count-1)/fps*hz)+1)] + [count-1]))
        directory.mkdir(parents=True, exist_ok=True)
        frames = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Could not decode frame {index}: {video}')
            path = directory/f'{index:08d}.jpg'
            if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise RuntimeError('Could not write judge frame')
            frames.append({'path': str(path), 'source_frame': index, 'seconds': index/fps,
                           'sha256': file_hash(path)})
        return frames
    finally:
        cap.release()


def render(template, row, report, frames):
    values = {'video': 'Chronological video frames attached at seconds: ' +
              ', '.join(f'{f["seconds"]:.3f}' for f in frames),
              'instruction': row['question'],
              'gold answer': '\n'.join(row['options'][i] for i in row['answer_idx']),
              'report': report}
    return re.sub(r'\{(video|instruction|gold answer|report)\}', lambda m: values[m[1]], template)


def judge_one(prompt, frames, *, model, endpoint, cache_dir, client):
    protocol = {'model': model, 'endpoint': endpoint, 'prompt': prompt,
                'frames': [{k: f[k] for k in ('source_frame', 'seconds', 'sha256')} for f in frames],
                'temperature': 0, 'max_tokens': 1600, 'response_format': {'type': 'json_object'}}
    signature = digest(protocol)
    path = Path(cache_dir)/(signature+'.json')
    if path.exists():
        saved = read(path)
        if saved['request'] != protocol:
            raise ValueError('Cache request mismatch')
    else:
        content = [{'type': 'text', 'text': prompt}]
        for frame in frames:
            frame_path = Path(frame['path'])
            if file_hash(frame_path) != frame['sha256']:
                raise ValueError('Frame changed after request preparation')
            data = base64.b64encode(frame_path.read_bytes()).decode()
            content.append({'type': 'image_url', 'image_url': {
                'url': 'data:image/jpeg;base64,'+data, 'detail': 'high'}})
        response = client.chat.completions.create(model=model, temperature=0, max_tokens=1600,
                    response_format={'type': 'json_object'}, messages=[{'role': 'user', 'content': content}])
        saved = {'request': protocol, 'response': response.model_dump()}
        write(path, saved)  # Preserve malformed/truncated responses before validation.
    response = saved['response']
    choice = response['choices'][0]
    if choice['finish_reason'] != 'stop':
        raise ValueError('Incomplete judge response; inspect the preserved cache')
    return {**validate(loads(choice['message']['content'])),
            'judge_model': response['model'], 'response_path': str(path)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--video-root', type=Path, required=True,
                   help='Contains <question_type>/<question_id>.mp4; metadata video_path overrides this')
    p.add_argument('--output', type=Path, required=True, help='Dedicated run directory')
    p.add_argument('--prompt', type=Path, default=ROOT/'LLM_JUDGE.txt')
    p.add_argument('--model', default='gpt-4.1-2025-04-14')
    p.add_argument('--base-url', default=os.environ.get('OPENAI_BASE_URL') or
                   os.environ.get('TEACHER_BASE_URL') or 'https://api.openai.com/v1')
    p.add_argument('--sample-hz', type=float, default=4)
    p.add_argument('--dry-run', action='store_true', help='Validate inputs/media paths without writing or API calls')
    a = p.parse_args(argv)
    if not math.isfinite(a.sample_hz) or a.sample_hz <= 0:
        p.error('--sample-hz must be finite and positive')
    metadata, predictions = load_by_id(a.metadata), load_by_id(a.predictions)
    unknown = predictions.keys()-metadata.keys()
    if unknown:
        raise ValueError('Unknown prediction IDs: '+', '.join(sorted(unknown)))
    # Failed/absent reports count toward missing coverage; abstentions with reports are judged.
    reports = {qid: row for qid, row in predictions.items()
               if isinstance(row.get('report'), str) and row['report'].strip()}
    inputs = prepare_inputs(metadata, reports, 'report')
    template = a.prompt.read_text(encoding='utf-8')
    if not all('{'+key+'}' in template for key in ('video', 'instruction', 'gold answer', 'report')):
        raise ValueError('Prompt must contain the four video rubric placeholders')
    videos = {}
    for row, report in inputs:
        qid = row['question_id']
        category = row.get('question_type', qid.split('_')[0])
        if not all(re.fullmatch(r'[A-Za-z0-9_-]+', value) for value in (qid, category)):
            raise ValueError('Unsafe question ID or category')
        video = Path(row.get('video_path') or Path(category)/(qid+'.mp4'))
        video = video if video.is_absolute() else a.video_root/video
        if not video.is_file():
            raise FileNotFoundError(video)
        videos[qid] = video.resolve()
    missing = sorted(metadata.keys()-reports.keys())
    summary = {'metadata_questions': len(metadata), 'reports': len(inputs), 'missing_reports': missing}
    if a.dry_run:
        print(dumps(summary, indent=2))
        return
    if not inputs:
        raise ValueError('No nonempty reports to judge')
    if a.output.resolve() in (a.metadata.resolve(), a.predictions.resolve(), a.prompt.resolve()):
        raise ValueError('Output must not replace an input')
    manifest = {**summary, 'metadata_sha256': file_hash(a.metadata),
                'predictions_sha256': file_hash(a.predictions), 'prompt_sha256': file_hash(a.prompt),
                'model': a.model, 'endpoint': a.base_url, 'sample_hz': a.sample_hz,
                'videos': {q: {'path': str(v), 'sha256': file_hash(v)} for q, v in videos.items()},
                'gold_policy': 'All accepted option texts in one request',
                'frame_policy': 'Chronological sampling plus final frame; original resolution; JPEG quality 90'}
    manifest_path = a.output/'input_manifest.json'
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise ValueError('Inputs or protocol changed; choose another output directory')
    write(manifest_path, manifest)
    from openai import OpenAI
    key = os.environ.get('OPENAI_API_KEY') or os.environ.get('TEACHER_API_KEY')
    if not key:
        raise ValueError('Set OPENAI_API_KEY or TEACHER_API_KEY')
    records = []
    with OpenAI(api_key=key, base_url=a.base_url, timeout=180, max_retries=0) as client:
        for row, report in inputs:
            qid = row['question_id']
            frames = sample_frames(videos[qid], a.output/'frames'/qid, a.sample_hz)
            write(a.output/'frames'/qid/'manifest.json', frames)
            result = judge_one(render(template, row, report, frames), frames, model=a.model,
                               endpoint=a.base_url, cache_dir=a.output/'responses', client=client)
            records.append({'question_id': qid, **result})
    means = {k: sum(r[k] for r in records)/len(records) for k in SCORES}
    write(a.output/'results.json', {'manifest': manifest, 'per_sample': records,
          'reports_only_means': means, 'report_coverage': len(records)/len(metadata),
          'status': 'complete' if not missing else 'partial_coverage'})
    print(dumps({'reports_only_means': means, **summary}, indent=2))


if __name__ == '__main__':
    main()
