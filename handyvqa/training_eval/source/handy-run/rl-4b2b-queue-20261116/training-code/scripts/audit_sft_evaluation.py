#!/usr/bin/env python3
"""Audit test integrity, prompt compatibility, token sizes and resource assumptions."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

from gu_sft.rollout import atomic_json, load_test_prompts, sha256, model_identity
from gu_sft.evaluate_test import load_subset
from gu_sft.infer import encode_prompt, visual_settings
from gu_sft.vision import make_frame_loader, processor_image_kwargs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test-dir', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--tools-config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = Path(args.output)
    if out.exists():
        raise ValueError('Audit directory already exists')
    out.mkdir(parents=True)
    root = Path(args.test_dir)
    prompts = load_test_prompts(root)
    gold, _ = load_subset(root)
    manifest = json.loads((root / 'preparation.json').read_text())
    assert sha256(root / 'media_manifest.jsonl') == manifest['output_sha256']['media_manifest.jsonl']
    media = [json.loads(x) for x in (root / 'media_manifest.jsonl').read_text().splitlines()]
    by_id = {r['question_id']: r for r in prompts}
    assert len(media) == len(prompts) == len({m['question_id'] for m in media})
    def verify(m):
        path = Path(m['video_path'])
        assert str(path) == by_id[m['question_id']]['input']
        assert path.stat().st_size == m['bytes'] and sha256(path) == m['sha256'], path
        assert m['full_decode_verified']
        return m['question_id']
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, _ in enumerate(pool.map(verify, media), 1):
            if i % 1000 == 0:
                print(f'Checksummed {i}/{len(media)} videos', flush=True)
    training = []
    for name in ('train.jsonl', 'validation.jsonl'):
        file = root.parent / 'handyvqa-prepared-v1' / name
        training.extend(json.loads(x) for x in file.read_text().splitlines())
    templates = {(r['system'], r['instruction'].rsplit('\n\n', 1)[0]) for r in training}
    assert len(templates) == 1
    assert all((r['system'], r['instruction'].rsplit('\n\n', 1)[0]) in templates for r in prompts)
    training_hashes = {r.get('video_sha256') for r in training} - {None}
    overlap = dict(exact_video_hashes=len(training_hashes & {r['sha256'] for r in media}))
    for key in ('narration_uid', 'video_id'):
        overlap[key] = len({r.get(key) for r in training} & {r.get(key) for r in prompts} - {None})
        overlap[key + '_test_questions'] = sum(r.get(key) in {t.get(key) for t in training} for r in prompts)
    instructions = {r['instruction'] for r in training}
    overlap['exact_instruction_test_questions'] = sum(r['instruction'] in instructions for r in prompts)
    def question(row):
        return ' '.join(json.loads(row['instruction'].rsplit('\n\n', 1)[1])['question'].lower().split())
    trained_questions = {(r['narration_uid'], question(r)) for r in training}
    overlap['same_narration_and_question_text'] = sum((r['narration_uid'], question(r)) in trained_questions for r in prompts)
    # Stratify by category, add long clips and questions with >5 options. No label-based selection.
    selected = []
    for category in sorted({r['question_type'] for r in prompts}):
        candidates = [r for r in prompts if r['question_type'] == category]
        selected.extend([candidates[0]['question_id'], candidates[len(candidates)//2]['question_id']])
    selected.append(max(media, key=lambda r: r['frames'] * r['width'] * r['height'])['question_id'])
    selected.append(max(prompts, key=lambda r: len(r['options']))['question_id'])
    selected = list(dict.fromkeys(selected))
    atomic_json(out / 'pilot-question-ids.json', selected)
    from transformers import AutoProcessor
    settings = visual_settings(args.model, {}, Path(args.model) / 'gu_sft_config.json')
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True, **processor_image_kwargs(settings))
    loader = make_frame_loader(settings)
    tokens = {}
    for qid in selected:
        tokens[qid] = int(encode_prompt(proc, loader, by_id[qid])['input_ids'].shape[1])
    tools = json.loads(Path(args.tools_config).read_text())
    models = {}
    for role, path in (('policy', args.model), ('tool_vlm', tools['qwen_model'])):
        ident = model_identity(path)
        cfg = json.loads((Path(path) / 'config.json').read_text())['text_config']
        models[role] = dict(path=path, weight_gib=sum(v[0] for v in ident['weights'].values()) / 2**30,
                            bf16_kv_gib_per_1024_tokens=2 * cfg['num_hidden_layers'] * cfg['num_key_value_heads']
                            * cfg['head_dim'] * 2 * 1024 / 2**30)
    n = len(prompts)
    scenarios = [dict(assumed_minutes_per_question=t, serial_pair_hours=n*t/60,
                      allocated_gpu_hours=2*n*t/60, hours_with_two_pairs=n*t/120)
                 for t in (5, 15, 30)]
    result = dict(questions=n, dataset_split=manifest.get('dataset_split','test'),
                  excluded_multi_answer=manifest.get('excluded_multiple_answer_questions', manifest.get('excluded_questions',0)),
                  retained_multi_answer=sum(len(row['answer_idx'])>1 for row in gold),
                  sampling=manifest.get('sampling'),
                  categories=dict(Counter(r['question_type'] for r in prompts)),
                  option_counts=dict(Counter(len(r['options']) for r in prompts)),
                  media_bytes=sum(r['bytes'] for r in media), every_media_checksum_verified=True,
                  previous_full_decode_verified=True, training_template_matches=True,
                  training_overlap=overlap, models=models, pilot_prompt_tokens=tokens,
                  policy_images_per_clip=dict(Counter(math.ceil(r['frames']/settings['sample_interval']) for r in media)),
                  preprocessing=settings, scenarios=scenarios,
                  estimate_is_measured=False, allocation_per_worker=dict(gpu_type='H200', gpus=2, cpus=8, ram_gib=192),
                  temporary_disk_budget_gib_per_worker=10, results_disk_budget_gib=50,
                  gpu_smoke_required=True)
    atomic_json(out / 'audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
