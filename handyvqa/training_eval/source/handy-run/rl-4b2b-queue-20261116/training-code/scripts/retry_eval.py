"""Retain completed answers, rerun the complement, and audit mixed-run results."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile

from gu_sft.evaluate_test import load_subset, score
from gu_sft.merge_rollouts import merge
from gu_sft.rollout import atomic_json, load_test_prompts, model_identity, parse_action, sha256
from scripts.eval_domains import prepare as prepare_domains, read_jsonl, write_jsonl


def reusable(record, prompt):
    """Success means a valid final response, never agreement with a gold label."""
    if (record.get('simulation_only') or record.get('valid') is not True
            or record.get('stop_reason') != 'final_answer' or record.get('error')):
        return False
    if any(record.get(k) != prompt.get(k) for k in ('question_id', 'input', 'instruction')):
        raise ValueError('Retained record differs from its source prompt')
    if record.get('stage') != 'answer' or record.get('context') != 'tool_rollout':
        raise ValueError('Unexpected retained evaluation context')
    try:
        options = json.loads(prompt['instruction'].rsplit('\n\n', 1)[1])['options']
        kind, prediction = parse_action(record['response'], len(options))
    except (ValueError, TypeError, KeyError):
        return False
    return kind == 'answer' and prediction == record.get('prediction')


def prepare(source, previous, destination, retry_data, model):
    source, previous, destination, retry_data = map(lambda p: Path(p).resolve(),
                                                    (source, previous, destination, retry_data))
    rows, prompts = load_subset(source)
    load_test_prompts(source)
    if destination.exists() or retry_data.exists():
        raise ValueError('Use fresh combined-output and retry-data directories')
    # The existing merger checks all old shard provenance and duplicate IDs.
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for shard in previous.glob('shard-*'):
            if shard.is_dir():
                (stage/shard.name).symlink_to(shard, target_is_directory=True)
        old_records = read_jsonl(merge(stage, source, allow_partial=True))
    manifests = list(previous.glob('shard-*/run.json'))
    old_model = json.loads(manifests[0].read_text())['model']
    if old_model != model_identity(model):
        raise ValueError('Retained samples belong to another policy checkpoint')
    retained = {r['question_id']:r for r in old_records if reusable(r, prompts[r['question_id']])}
    retry_ids = [r['question_id'] for r in rows if r['question_id'] not in retained]
    if not retry_ids:
        raise ValueError('All questions already have successful final answers')
    destination.mkdir(parents=True)
    (destination/'retained/records').mkdir(parents=True)
    (destination/'retained/manifests').mkdir()
    entries = {}
    for record in previous.glob('shard-*/records/*.json'):
        qid = record.stem
        if qid not in retained:
            continue
        copy = destination/'retained/records'/record.name
        shutil.copyfile(record, copy)
        manifest = record.parent.parent/'run.json'
        saved_manifest = destination/'retained/manifests'/(manifest.parent.name+'.json')
        shutil.copyfile(manifest, saved_manifest)
        entries[qid] = dict(record=str(copy), record_sha256=sha256(copy),
                            original_record=str(record), source_manifest=str(saved_manifest),
                            source_manifest_sha256=sha256(saved_manifest))
    parent = json.loads((source/'preparation.json').read_text())
    if sha256(source/'media_manifest.jsonl') != parent['output_sha256']['media_manifest.jsonl']:
        raise ValueError('Source media manifest checksum differs')
    retry_data.mkdir(parents=True)
    selected = set(retry_ids)
    retry_rows = [r for r in rows if r['question_id'] in selected]
    for name in ('test.jsonl', 'test_prompts.jsonl', 'media_manifest.jsonl'):
        write_jsonl(retry_data/name, [r for r in read_jsonl(source/name) if r['question_id'] in selected])
    atomic_json(retry_data/'labels.json', {r['question_id']:r['answer_idx'] for r in retry_rows})
    atomic_json(retry_data/'preparation.json', dict(parent,
        retained_questions=len(retry_ids), categories=dict(Counter(r['question_type'] for r in retry_rows)),
        multiple_answer_questions=sum(len(r['answer_idx'])>1 for r in retry_rows),
        parent_bundle=str(source), parent_preparation_sha256=sha256(source/'preparation.json'),
        sampling='complement_of_valid_final_answers_independent_of_correctness',
        output_sha256={name:sha256(retry_data/name) for name in parent['output_sha256']}))
    load_subset(retry_data)
    load_test_prompts(retry_data)
    plan = dict(version=1, source=str(source), source_preparation_sha256=sha256(source/'preparation.json'),
        previous_root=str(previous), combined_root=str(destination), retry_data=str(retry_data),
        retry_preparation_sha256=sha256(retry_data/'preparation.json'), model=old_model,
        total=len(rows), retained=entries, retry_question_ids=retry_ids,
        selection='valid_final_answer_regardless_of_correctness',
        protocol='mixed_tracking_schedules_preserving_previous_completed_answers')
    atomic_json(destination/'retention.json', plan)
    return dict(total=len(rows), retained=len(retained), retry=len(retry_ids), manifest=str(destination/'retention.json'))


def combine(root, manifest):
    plan = json.loads(Path(manifest).read_text())
    root, source, retry_data = Path(root).resolve(), Path(plan['source']), Path(plan['retry_data'])
    destination = Path(plan['combined_root'])
    if sha256(source/'preparation.json') != plan['source_preparation_sha256']:
        raise ValueError('Full source bundle changed')
    if sha256(retry_data/'preparation.json') != plan['retry_preparation_sha256']:
        raise ValueError('Retry source bundle changed')
    rows, prompts = load_subset(source)
    retry_rows, _ = load_subset(retry_data)
    retry_ids = {r['question_id'] for r in retry_rows}
    expected = {r['question_id'] for r in rows}
    retained_ids = set(plan['retained'])
    if (retry_ids != set(plan['retry_question_ids']) or retry_ids & retained_ids
            or retry_ids | retained_ids != expected):
        raise ValueError('Retained/retry questions are not a disjoint full partition')
    manifests = list(root.glob('shard-*/run.json'))
    if not manifests or any(json.loads(p.read_text())['model'] != plan['model'] for p in manifests):
        raise ValueError('Retry policy differs from retained policy')
    # Recheck completeness/provenance even when a previous scoring attempt failed.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for shard in root.glob('shard-*'):
            if shard.is_dir():
                (stage/shard.name).symlink_to(shard, target_is_directory=True)
        predictions = read_jsonl(merge(stage, retry_data))
    provenance = {}
    by_id = {}
    for qid, entry in plan['retained'].items():
        if sha256(entry['record']) != entry['record_sha256'] or sha256(entry['source_manifest']) != entry['source_manifest_sha256']:
            raise ValueError('Retained evidence changed')
        value = json.loads(Path(entry['record']).read_text())
        if not reusable(value, prompts[qid]):
            raise ValueError('Retained response no longer validates')
        by_id[qid] = value
        provenance[qid] = dict(origin='retained', **entry)
    for value in predictions:
        qid = value['question_id']
        if qid in by_id:
            raise ValueError('Retry overwrote a retained answer')
        by_id[qid] = value
        provenance[qid] = dict(origin='retry', attempt_dir=value.get('attempt_dir'), root=str(root))
    combined = [by_id[r['question_id']] for r in rows]
    metrics = score(rows, prompts, combined)
    metrics['evaluation_protocol'] = plan['protocol']
    metrics['retained_questions'] = len(retained_ids)
    metrics['retried_questions'] = len(retry_ids)
    write_jsonl(destination/'predictions.jsonl', combined)
    atomic_json(destination/'metrics.json', metrics)
    atomic_json(destination/'prediction-provenance.json', dict(
        protocol=plan['protocol'], retention_manifest_sha256=sha256(manifest), questions=provenance,
        retry_manifests={str(p):sha256(p) for p in manifests}))
    domains = destination/'domain-data'
    groups = prepare_domains(source, domains)
    for name, info in groups['domains'].items():
        target = destination/name
        target.mkdir(exist_ok=True)
        ids = set(info['question_ids'])
        domain_predictions = [r for r in combined if r['question_id'] in ids]
        domain_rows, domain_prompts = load_subset(domains/name)
        write_jsonl(target/'predictions.jsonl', domain_predictions)
        domain_metrics = score(domain_rows, domain_prompts, domain_predictions)
        domain_metrics['evaluation_protocol'] = plan['protocol']
        atomic_json(target/'metrics.json', domain_metrics)
    return dict(total=len(combined), retained=len(retained_ids), retried=len(retry_ids),
                predictions=str(destination/'predictions.jsonl'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    for name in ('source','previous','destination','retry-data','model'):
        prep.add_argument('--'+name, required=True)
    merged = sub.add_parser('merge')
    merged.add_argument('--root', required=True)
    merged.add_argument('--manifest', required=True)
    args = vars(p.parse_args())
    command = args.pop('command')
    print(json.dumps((prepare if command=='prepare' else combine)(**args), indent=2))


if __name__ == '__main__':
    main()
