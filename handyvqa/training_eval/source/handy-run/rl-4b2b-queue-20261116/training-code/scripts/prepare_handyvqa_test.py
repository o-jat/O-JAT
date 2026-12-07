#!/usr/bin/env python3
"""Verify and merge the two local HanDyVQA test shards without changing them.

The official Hub SHA-256 covers test.jsonl, not locally extracted video clips.
Record local clip hashes separately and preserve every accepted answer index.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gu_sft.task_prompt import TASK_INSTRUCTION, format_instruction

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def validate_questions(rows, expected_split='test'):
    if expected_split not in ('test', 'val'):
        raise ValueError('Evaluation split must be test or val')
    seen = set()
    for row in rows:
        for key in ('question_id', 'question_type', 'video_id'):
            if not isinstance(row.get(key), str) or not re.fullmatch(r'[A-Za-z0-9_-]+', row[key]):
                raise ValueError(f'Unsafe or missing {key}')
        qid = row['question_id']
        if qid in seen:
            raise ValueError(f'Duplicate question: {qid}')
        seen.add(qid)
        if row['optional_split'] != expected_split:
            raise ValueError(f'Non-{expected_split} annotation: {qid}')
        if not isinstance(row['question'], str) or not row['question'].strip():
            raise ValueError(f'Invalid question: {qid}')
        options, answers = row['options'], row['answer_idx']
        if (not isinstance(options, list) or not options
                or any(not isinstance(o, str) or not o.strip() for o in options)):
            raise ValueError(f'Invalid options: {qid}')
        if (not isinstance(answers, list) or not answers
                or any(type(i) is not int or not 0 <= i < len(options) for i in answers)
                or len(answers) != len(set(answers))):
            raise ValueError(f'Invalid accepted answer indices: {qid}')
    return seen


def prompt_template(training_rows):
    templates = set()
    for row in training_rows:
        prefix, suffix = row['instruction'].rsplit('\n\n', 1)
        question = json.loads(suffix)
        if set(question) != {'question', 'options'}:
            raise ValueError('Unexpected training instruction template')
        templates.add((row['system'], prefix + '\n\n'))
    if len(templates) != 1:
        raise ValueError('Training data has multiple prompt templates')
    system, _ = templates.pop()
    return system, TASK_INSTRUCTION + '\n\n'


def make_prompt(question, final_root, system, prefix):
    # Use an allowlist so answer indices, masks, and target outputs cannot leak.
    return {
        'question_id': question['question_id'],
        'question_type': question['question_type'],
        'video_id': question['video_id'],
        'narration_uid': question['narration_uid'],
        'system': system,
        'instruction': format_instruction(question),
        'input': str(final_root / 'videos' / question['question_type'] / (question['question_id'] + '.mp4')),
        'options': question['options'],
        'history': [],
    }


def inspect_video(path, ffmpeg, ffprobe):
    result = subprocess.run([
        str(ffprobe), '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=codec_name,width,height,avg_frame_rate,start_time,duration,nb_frames:format=duration',
        '-of', 'json', str(path)], capture_output=True, text=True, timeout=60)
    if result.returncode or result.stderr.strip():
        raise ValueError('ffprobe failed: ' + result.stderr[-1000:])
    data = json.loads(result.stdout)
    stream = data['streams'][0]
    duration = float(stream.get('duration') or data['format']['duration'])
    num, den = stream['avg_frame_rate'].split('/')
    fps = float(num) / float(den)
    frames = int(stream['nb_frames'])
    start = float(stream.get('start_time', 0))
    if (stream['codec_name'] != 'h264' or stream['height'] != 480 or stream['width'] <= 0
            or not math.isfinite(duration) or not 0 < duration <= 5.12
            or not math.isfinite(fps) or abs(fps - 30) > 0.01
            or not math.isfinite(start) or abs(start) > 0.08
            or frames <= 0 or abs(frames - duration * 30) > 3):
        raise ValueError('Unexpected clip format/duration/frame count')
    result = subprocess.run([
        str(ffmpeg), '-nostdin', '-v', 'error', '-xerror', '-threads', '1',
        '-i', str(path), '-map', '0:v:0', '-threads', '1', '-f', 'null', '-'],
        capture_output=True, text=True, timeout=120)
    if result.returncode or result.stderr.strip():
        raise ValueError('Full decode failed: ' + result.stderr[-1000:])
    return dict(codec=stream['codec_name'], width=stream['width'], height=stream['height'],
                duration_seconds=duration, fps=fps, frames=frames, full_decode_verified=True)


def write_json(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host-a', type=Path, required=True)
    parser.add_argument('--host-b', type=Path, required=True)
    parser.add_argument('--official-root', type=Path, required=True)
    parser.add_argument('--training-data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ffmpeg-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    target = args.output.resolve()
    staging = target.with_name(target.name + '.preparing')
    if target.exists() or staging.exists():
        raise ValueError('Output/staging already exists; inspect it before retrying')
    official = args.official_root.resolve()
    tree = json.loads((official / 'repo_root_tree.json').read_text())
    metadata_entry = next(x for x in tree if x['path'] == 'test.jsonl')
    official_hash = metadata_entry['lfs']['oid']
    for path in (official / 'test.jsonl', args.host_b / 'metadata/test.jsonl'):
        if digest(path) != official_hash:
            raise ValueError(f'Official test metadata SHA-256 mismatch: {path}')
    questions = read_jsonl(official / 'test.jsonl')
    ids = validate_questions(questions)
    if len(ids) != 9431:
        raise ValueError(f'Expected 9431 official test questions, got {len(ids)}')
    training = read_jsonl(args.training_data)
    if ids & {r['question_id'] for r in training}:
        raise ValueError('Test questions overlap the training question IDs')
    system, prefix = prompt_template(training)
    source_roots = {'A': args.host_a.resolve(), 'B': args.host_b.resolve()}
    inventory = {}
    for host, root in source_roots.items():
        for path in (root / 'videos').rglob('*.mp4'):
            relative = str(path.relative_to(root))
            if relative in inventory:
                raise ValueError(f'Duplicate clip across hosts: {relative}')
            inventory[relative] = (host, path)
    expected_paths = {f"videos/{q['question_type']}/{q['question_id']}.mp4" for q in questions}
    if set(inventory) != expected_paths:
        raise ValueError(f'Coverage mismatch: missing={len(expected_paths-set(inventory))}, unexpected={len(set(inventory)-expected_paths)}')
    signature = json.loads((args.host_b / 'assignment.json').read_text())['clip_config_signature']
    staging.mkdir(parents=True)
    errors, media = [], []
    started = time.monotonic()

    def check(question):
        qid = question['question_id']
        relative = f"videos/{question['question_type']}/{qid}.mp4"
        host, path = inventory[relative]
        try:
            before = path.stat()
            sha = digest(path)
            record_path = source_roots[host] / 'records' / (qid + '.json')
            record_verified = False
            if host == 'B' or record_path.exists():
                record = json.loads(record_path.read_text())
                if (record['question_id'] != qid or record['video_uid'] != question['video_id']
                        or record['bytes'] != before.st_size or record['sha256'] != sha
                        or record['config_signature'] != signature):
                    raise ValueError('Saved extraction record mismatch')
                record_verified = True
            details = inspect_video(path, args.ffmpeg_dir / 'ffmpeg', args.ffmpeg_dir / 'ffprobe')
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('Source changed while verifying')
            return dict(question_id=qid, video_id=question['video_id'], video_path=relative,
                        source_host=host, source_path=str(path), bytes=before.st_size,
                        sha256=sha, extraction_record_verified=record_verified, **details), None
        except Exception as exc:
            return None, {'question_id': qid, 'path': str(path), 'error': str(exc)}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, (result, error) in enumerate(pool.map(check, questions), 1):
            if error:
                errors.append(error)
            else:
                media.append(result)
            if index % 250 == 0 or index == len(questions):
                print(json.dumps({'verified': index, 'total': len(questions), 'errors': len(errors),
                                  'elapsed_seconds': round(time.monotonic() - started, 1)}), flush=True)
    if errors:
        write_json(staging / 'verification_errors.json', errors)
        raise ValueError(f'{len(errors)} failed videos; merged dataset was not published')
    by_id = {r['question_id']: r for r in media}
    for item in media:
        dest = staging / item['video_path']
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item['source_path'], dest)
        if digest(dest) != item['sha256']:
            raise ValueError(f'Copy checksum mismatch: {dest}')
    # Keep the original official annotations byte-for-byte, alongside path-enriched rows.
    shutil.copy2(official / 'test.jsonl', staging / 'test.official.jsonl')
    enriched = [{**q, 'video_path': by_id[q['question_id']]['video_path'],
                 'input': str(target / by_id[q['question_id']]['video_path']),
                 'video_sha256': by_id[q['question_id']]['sha256']} for q in questions]
    prompts = [make_prompt(q, target, system, prefix) for q in questions]
    write_json(staging / 'test.json', enriched)
    write_jsonl(staging / 'test.jsonl', enriched)
    write_jsonl(staging / 'test_prompts.jsonl', prompts)
    write_json(staging / 'labels.json', {q['question_id']: q['answer_idx'] for q in questions})
    write_jsonl(staging / 'media_manifest.jsonl', media)
    train_videos = {r['video_id'] for r in training}
    train_narrations = {r['narration_uid'] for r in training}
    write_json(staging / 'train_test_overlap.json', {
        'test_questions': len(questions), 'training_questions': len({r['question_id'] for r in training}),
        'question_id_overlap': 0,
        'shared_source_video_ids': len({q['video_id'] for q in questions} & train_videos),
        'test_questions_on_shared_source_videos': sum(q['video_id'] in train_videos for q in questions),
        'shared_narration_ids': len({q['narration_uid'] for q in questions} & train_narrations),
        'test_questions_with_shared_narrations': sum(q['narration_uid'] in train_narrations for q in questions),
        'official_split_preserved': True,
    })
    provenance = staging / 'provenance'
    provenance.mkdir()
    for name in ('download_manifest.json', 'repo_info.json', 'repo_root_tree.json'):
        shutil.copy2(official / name, provenance / name)
    report = {
        'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'official_repo': 'aist-cvrt/HanDyVQA',
        'official_revision': json.loads((official / 'download_manifest.json').read_text())['revision'],
        'official_test_sha256': official_hash, 'official_metadata_hash_verified': True,
        'official_extracted_video_checksums_available': False,
        'clips': len(media), 'source_hosts': dict(Counter(r['source_host'] for r in media)),
        'categories': dict(Counter(q['question_type'] for q in questions)),
        'media_bytes': sum(r['bytes'] for r in media), 'fully_decoded_clips': len(media),
        'extraction_records_verified': sum(r['extraction_record_verified'] for r in media),
        'copy_checksums_verified': len(media), 'multi_answer_questions': sum(len(q['answer_idx']) > 1 for q in questions),
        'answer_indices_preserved': True, 'train_question_overlap': 0,
        'train_source_video_overlap': len({q['video_id'] for q in questions} & {r['video_id'] for r in training}),
        'prompt_context': 'empty_history_first_tool_turn', 'prompt_target_leakage': False,
        'training_template_source': str(args.training_data.resolve()),
        'training_template_sha256': digest(args.training_data),
        'answer_mask_annotations_downloaded': False,
        'output_sha256': {p.name: digest(p) for p in staging.iterdir() if p.is_file()},
    }
    write_json(staging / 'preparation.json', report)
    (staging / 'README.txt').write_text(
        'HanDyVQA full test set: 9431 video clips. Original host A/B files are preserved.\n'
        'test.json / test.jsonl: official annotations plus merged local input/video_path/video_sha256.\n'
        'test.official.jsonl: unchanged official annotations, verified against the Hugging Face LFS SHA-256.\n'
        'labels.json: all accepted zero-based answer indices, including 804 multi-answer questions.\n'
        'test_prompts.jsonl: training system/instruction template with no labels and empty histories.\n'
        'These prompts start a tool rollout. gu_sft.infer --stage segment can check/generate the first turn;\n'
        'the current supplied-history infer/evaluate commands are not a complete official test runner.\n'
        'Do not fabricate tool histories or collapse answer_idx lists to one answer.\n'
        'Annotation mask references are preserved; mask image files are not included (not required for video QA).\n'
        'All clips passed full decoding and format checks. Host B matched saved extraction SHA-256 records.\n'
        'The official repository does not publish extracted-video hashes; host A hashes are a local baseline.\n'
        'media_manifest.jsonl records local hashes, source paths and verification details.\n'
        'preparation.json records the pinned official revision and preparation checks.\n', encoding='utf-8')
    os.rename(staging, target)
    print(json.dumps({'output': str(target), **report}, indent=2), flush=True)


if __name__ == '__main__':
    main()
