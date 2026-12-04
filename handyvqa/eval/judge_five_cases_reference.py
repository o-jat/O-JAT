#!/usr/bin/env python3
"""Evaluate the requested five cases with LLM_JUDGE.txt and actual video frames."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.direct_handyvqa import credentials
from task_data import atomic_text, file_hash, loads, write

IDS = ['parts_0863', 'location_1615', 'action_1264', 'objects_1576', 'process_1117']
METHODS = ['gpt4o_zero_shot', 'ovad', 'videoexplorer', 'rl8b']
SCORES = ['answer_score', 'object_identification', 'temporal_tracking', 'faithfulness',
          'completeness', 'coherent_reasoning', 'final_rate']
SOURCE = ROOT / 'transfer/human-eval-10cases-organized-20261119'


def prepare(out):
    import cv2
    prompt_path = ROOT / 'LLM_JUDGE.txt'
    template = prompt_path.read_text()
    metadata_path = ROOT / 'handyvqa_validation_download/metadata/validation.jsonl'
    metadata = {r['question_id']: r for r in map(loads, metadata_path.read_text().splitlines())}
    atomic_text(out / 'prompt_template.txt', template)
    jobs, videos = [], {}
    for qid in IDS:
        row = metadata[qid]
        video = SOURCE / qid / 'videos' / f'{qid}.mp4'
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert fps > 0 and count > 0, qid
        # Sample at 4 Hz, including the last frame, identically for every method.
        indices = sorted(set([round(i * fps / 4) for i in range(int((count - 1) / fps * 4) + 1)] + [count - 1]))
        frames = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            assert ok, (qid, index)
            path = out / 'frames' / qid / f'{index:05d}.jpg'
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            frames.append({'path': str(path), 'source_frame': index, 'seconds': index / fps,
                           'sha256': file_hash(path)})
        cap.release()
        videos[qid] = {'path': str(video), 'sha256': file_hash(video), 'fps': fps,
                       'source_frames': count, 'sampled_frames': frames}
        video_value = (f'{qid}.mp4; chronological video frames attached at seconds: '
                       + ', '.join(f'{f["seconds"]:.3f}' for f in frames))
        for method in METHODS:
            source = SOURCE / qid / method / 'QA_and_responses.txt'
            text = source.read_text()
            report = text.split('===== ORIGINAL FINAL EXPLANATION / REPORT =====\n', 1)[1].split('\n===== ', 1)[0].strip()
            assert report and row['question'] in text
            gold = '\n'.join(row['options'][i] for i in row['answer_idx'])
            for answer in (row['options'][i] for i in row['answer_idx']):
                assert answer in text
            # Replace only the four placeholders; preserve all rubric text verbatim.
            import re
            values = {'video': video_value, 'instruction': row['question'],
                      'gold answer': gold, 'report': report}
            rendered = re.sub(r'\{(video|instruction|gold answer|report)\}',
                              lambda match: values[match[1]], template)
            job = {'question_id': qid, 'method': method, 'instruction': row['question'],
                   'gold_indices': row['answer_idx'], 'gold': gold, 'report': report,
                   'source': str(source), 'source_sha256': file_hash(source),
                   'prompt': rendered, 'frames': frames}
            jobs.append(job)
    manifest = {'prompt_path': str(prompt_path), 'prompt_sha256': file_hash(prompt_path),
                'metadata_sha256': file_hash(metadata_path), 'script_sha256': file_hash(Path(__file__)),
                'question_ids': IDS, 'methods': METHODS, 'videos': videos,
                'report_policy': 'Original final explanation/report only; no tool traces or correctness annotations.',
                'instruction_policy': 'Original question text.',
                'gold_policy': 'All accepted answer texts in one request.',
                'video_policy': 'Chronological frames at 4 Hz plus final frame, original resolution, JPEG quality 90.',
                'model': 'gpt-4.1-2025-04-14', 'temperature': 0, 'max_tokens': 1600,
                'response_format': {'type': 'json_object'}, 'automatic_api_retries': 0}
    write(out / 'input_manifest.json', manifest)
    write(out / 'inputs.json', jobs)
    return jobs, manifest


def validate(value):
    assert isinstance(value, dict) and set(value) == set(SCORES + ['reason']), 'Invalid fields'
    assert all(type(value[k]) is int and 1 <= value[k] <= 5 for k in SCORES), 'Invalid scores'
    assert isinstance(value['reason'], str) and value['reason'].strip(), 'Missing reason'
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    out = args.output.resolve()
    jobs, manifest = prepare(out)
    print(f'Prepared {len(jobs)} judgements; {len(jobs[0]["frames"])} frames per video; exact prompt SHA256 {manifest["prompt_sha256"]}', flush=True)
    if args.dry_run:
        return
    from openai import OpenAI
    key, endpoint = credentials()
    def evaluate(job):
        content = [{'type': 'text', 'text': job['prompt']}]
        for frame in job['frames']:
            data = base64.b64encode(Path(frame['path']).read_bytes()).decode()
            content.append({'type': 'image_url', 'image_url': {
                'url': 'data:image/jpeg;base64,' + data, 'detail': 'high'}})
        request = {'model': manifest['model'], 'temperature': 0, 'max_tokens': 1600,
                   'response_format': manifest['response_format'],
                   'messages': [{'role': 'user', 'content': content}]}
        signature = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        target = out / 'responses' / job['question_id'] / f'{job["method"]}.json'
        if target.exists():
            saved = loads(target.read_text())
            assert saved['request_sha256'] == signature, 'Changed request'
        else:
            # Save a readable exact prompt and image provenance without duplicating base64.
            write(out / 'requests' / job['question_id'] / f'{job["method"]}.json', {
                'request_sha256': signature, 'endpoint': endpoint,
                'model': request['model'], 'temperature': 0, 'max_tokens': 1600,
                'response_format': request['response_format'], 'user_prompt': job['prompt'],
                'frames': job['frames']})
            with OpenAI(api_key=key, base_url=endpoint, timeout=180, max_retries=0) as client:
                response = client.chat.completions.create(**request)
            saved = {'request_sha256': signature, 'response': response.model_dump()}
            write(target, saved)
        response = saved['response']
        choice = response['choices'][0]
        assert choice['finish_reason'] == 'stop', 'Incomplete response'
        judgement = validate(loads(choice['message']['content']))
        return {'question_id': job['question_id'], 'method': job['method'], **judgement,
                'judge_model': response['model'], 'response_path': str(target),
                'usage': response.get('usage')}
    records, errors = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate, j): j for j in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                record = future.result()
                records.append(record)
                print(f'{len(records)}/20 {record["question_id"]} {record["method"]}: final_rate={record["final_rate"]}', flush=True)
            except Exception as exc:
                errors.append({'question_id': job['question_id'], 'method': job['method'],
                               'error_type': type(exc).__name__, 'error': str(exc)})
                print(f'ERROR {job["question_id"]} {job["method"]}: {type(exc).__name__}', flush=True)
    records.sort(key=lambda r: (IDS.index(r['question_id']), METHODS.index(r['method'])))
    summary = {m: {k: sum(r[k] for r in records if r['method'] == m) /
                     len([r for r in records if r['method'] == m]) for k in SCORES}
               for m in METHODS if any(r['method'] == m for r in records)}
    write(out / 'results.json', {'status': 'complete' if not errors else 'incomplete',
          'completed_at': datetime.now(timezone.utc).isoformat(), 'manifest': manifest,
          'by_method': summary, 'per_sample': records, 'errors': errors})
    with (out / 'scores.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['question_id', 'method'] + SCORES + ['reason'])
        writer.writeheader()
        writer.writerows({k: r[k] for k in writer.fieldnames} for r in records)
    lines = ['| Case | GPT-4o zero-shot | O-VAD | VideoExplorer | 8B RL |',
             '|---|---:|---:|---:|---:|']
    for qid in IDS:
        rates = [str(next((r['final_rate'] for r in records if r['question_id'] == qid and r['method'] == m), 'ERROR')) for m in METHODS]
        lines.append('| ' + ' | '.join([qid] + rates) + ' |')
    lines.append('| Mean | ' + ' | '.join(f'{summary[m]["final_rate"]:.2f}' if m in summary else 'ERROR' for m in METHODS) + ' |')
    atomic_text(out / 'summary.txt', '\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    if errors:
        raise SystemExit('Some judgements failed; inspect results.json and preserved responses.')


if __name__ == '__main__':
    main()
