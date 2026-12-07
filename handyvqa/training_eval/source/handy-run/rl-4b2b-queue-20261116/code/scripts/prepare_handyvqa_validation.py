"""Verify official validation clips and adapt them to the existing eval bundle."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from gu_sft.infer import read_prompts
from scripts.prepare_handyvqa_test import (
    digest, inspect_video, make_prompt, prompt_template, read_jsonl,
    validate_questions, write_json, write_jsonl,
)


def prepare_validation(source, output, training_files, ffmpeg_dir, workers=2):
    source,output,ffmpeg_dir=Path(source).resolve(),Path(output).resolve(),Path(ffmpeg_dir).resolve()
    staging=output.with_name(output.name+'.preparing')
    if output.exists() or staging.exists():
        raise ValueError('Output or staging exists; choose a fresh destination')
    if workers<1:
        raise ValueError('workers must be positive')
    metadata=source/'metadata/validation.jsonl'
    provenance=json.loads((source/'metadata/validation.provenance.json').read_text())
    assignment=json.loads((source/'assignment.json').read_text())
    if digest(metadata)!=provenance['sha256'] or digest(metadata)!=assignment['metadata_sha256']:
        raise ValueError('Validation metadata differs from recorded provenance/assignment')
    questions=read_jsonl(metadata)
    ids=validate_questions(questions,expected_split='val')
    training=[r for path in training_files for r in read_jsonl(path)]
    overlap=sorted(ids & {r['question_id'] for r in training})
    if overlap:
        raise ValueError(f'Validation contains {len(overlap)} trained question IDs')
    system,prefix=prompt_template(training)
    expected={source/'videos'/q['question_type']/(q['question_id']+'.mp4') for q in questions}
    if set((source/'videos').rglob('*.mp4'))!=expected:
        raise ValueError('Validation clip inventory does not match annotations')
    staging.mkdir(parents=True)
    def check(question):
        qid=question['question_id']
        path=source/'videos'/question['question_type']/(qid+'.mp4')
        record=json.loads((source/'records'/(qid+'.json')).read_text())
        before=path.stat()
        sha=digest(path)
        if (record['question_id']!=qid or record['video_uid']!=question['video_id']
                or record['source_time']!=question['time'] or record['bytes']!=before.st_size
                or record['sha256']!=sha or record['config_signature']!=assignment['clip_config_signature']):
            raise ValueError(f'Extraction record mismatch: {qid}')
        details=inspect_video(path,ffmpeg_dir/'ffmpeg',ffmpeg_dir/'ffprobe')
        if path.stat().st_mtime_ns!=before.st_mtime_ns:
            raise ValueError(f'Clip changed during verification: {qid}')
        return dict(question_id=qid,video_path=str(path),sha256=sha,bytes=before.st_size,
                    extraction_record_verified=True,**details)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        media=[]
        for item in pool.map(check,questions):
            media.append(item)
            if len(media)%50==0:
                print(f'Verified and decoded {len(media)}/{len(questions)} validation clips',flush=True)
    media_by_id={m['question_id']:m for m in media}
    rows=[dict(q,input=media_by_id[q['question_id']]['video_path'],
               video_path=media_by_id[q['question_id']]['video_path'],
               video_sha256=media_by_id[q['question_id']]['sha256']) for q in questions]
    prompts=[make_prompt(q,source,system,prefix) for q in rows]
    # Filenames remain compatible with existing consumers; optional_split and
    # the manifest retain 'val'. No annotation is relabeled as test.
    write_jsonl(staging/'test.jsonl',rows)
    write_jsonl(staging/'test_prompts.jsonl',prompts)
    write_jsonl(staging/'media_manifest.jsonl',media)
    write_json(staging/'labels.json',{q['question_id']:q['answer_idx'] for q in rows})
    read_prompts(staging/'test_prompts.jsonl',stage='segment',check_media=True)
    manifest=dict(status='complete',dataset_split='val',subset='all_answers',source=str(source),
                  annotation_provenance=provenance,source_questions=len(rows),retained_questions=len(rows),
                  categories=dict(Counter(q['question_type'] for q in rows)),
                  multiple_answer_questions=sum(len(q['answer_idx'])!=1 for q in rows),
                  training_question_overlap=overlap,media_copied=False,every_media_full_decode_verified=True,
                  training_sources={str(Path(p).resolve()):digest(p) for p in training_files},
                  output_sha256={name:digest(staging/name) for name in
                    ('test.jsonl','test_prompts.jsonl','media_manifest.jsonl','labels.json')})
    write_json(staging/'preparation.json',manifest)
    staging.rename(output)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--training-data',nargs='+',required=True)
    p.add_argument('--ffmpeg-dir',required=True)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    print(json.dumps(prepare_validation(a.source_dir,a.output_dir,a.training_data,a.ffmpeg_dir,a.workers),indent=2))


if __name__=='__main__':
    main()
