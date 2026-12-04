"""Partition official evaluation data/results by category, without changing inference."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import tempfile

from gu_sft.evaluate_test import load_subset, score
from gu_sft.merge_rollouts import merge
from gu_sft.rollout import atomic_json, load_test_prompts, sha256

DOMAINS = {'ood': ('action', 'objects'), 'in_domain': ('location', 'parts', 'process', 'state')}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def partition(rows):
    ids = [r['question_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate source question IDs')
    known = {c for classes in DOMAINS.values() for c in classes}
    if any(r['question_type'] not in known for r in rows):
        raise ValueError('Unknown category; refusing to omit questions')
    return {name: [r for r in rows if r['question_type'] in classes]
            for name, classes in DOMAINS.items()}


def prepare(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    rows, prompts = load_subset(source)
    load_test_prompts(source)
    manifest = json.loads((source/'preparation.json').read_text())
    media = read_jsonl(source/'media_manifest.jsonl')
    if sha256(source/'media_manifest.jsonl') != manifest['output_sha256']['media_manifest.jsonl']:
        raise ValueError('Media manifest checksum mismatch')
    if len(media) != len(rows) or {m['question_id'] for m in media} != {r['question_id'] for r in rows}:
        raise ValueError('Media IDs differ from annotations')
    groups = partition(rows)
    if any(not group for group in groups.values()):
        raise ValueError('Both domain groups must be nonempty')
    expected = dict(source=str(source), source_preparation_sha256=sha256(source/'preparation.json'),
                    total=len(rows), domains={n: dict(categories=list(DOMAINS[n]), count=len(g),
                        question_ids=[r['question_id'] for r in g]) for n, g in groups.items()})
    if destination.exists():
        if json.loads((destination/'domains.json').read_text()) != expected:
            raise ValueError('Existing domain data differs from requested source')
        for name, group in groups.items():
            actual, _ = load_subset(destination/name)
            if actual != group:
                raise ValueError('Existing domain annotations differ')
        return expected
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/'data'
        stage.mkdir()
        for name, group in groups.items():
            target = stage/name
            target.mkdir()
            ids = {r['question_id'] for r in group}
            write_jsonl(target/'test.jsonl', group)
            write_jsonl(target/'test_prompts.jsonl', [prompts[r['question_id']] for r in group])
            write_jsonl(target/'media_manifest.jsonl', [m for m in media if m['question_id'] in ids])
            atomic_json(target/'labels.json', {r['question_id']: r['answer_idx'] for r in group})
            derived = dict(manifest, retained_questions=len(group), categories=dict(Counter(r['question_type'] for r in group)),
                           multiple_answer_questions=sum(len(r['answer_idx']) > 1 for r in group),
                           parent_bundle=str(source), parent_preparation_sha256=expected['source_preparation_sha256'],
                           domain=name, domain_categories=list(DOMAINS[name]), sampling=None,
                           output_sha256={f: sha256(target/f) for f in manifest['output_sha256']})
            atomic_json(target/'preparation.json', derived)
            load_subset(target)
            load_test_prompts(target)
        atomic_json(stage/'domains.json', expected)
        stage.rename(destination)
    return expected


def collect(root, source, context):
    """Validate provenance before reading committed records; exclude GPU-smoke outputs."""
    root, source = Path(root), Path(source)
    if context == 'tool_rollout':
        if not list(root.glob('shard-*/run.json')):
            return [], []
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            staging = Path(tmp)
            for shard in root.glob('shard-*'):
                if shard.is_dir():
                    (staging/shard.name).symlink_to(shard.resolve(), target_is_directory=True)
            records = read_jsonl(merge(staging, source, allow_partial=True))
        return records, sorted(str(p) for p in root.glob('shard-*/run.json'))
    manifest = root/'run.json'
    if not manifest.exists():
        return [], []
    identity = json.loads(manifest.read_text())
    ids = [r['question_id'] for r in load_test_prompts(source)]
    if (identity.get('prompts_sha256') != sha256(source/'test_prompts.jsonl') or
            identity.get('preparation_sha256') != sha256(source/'preparation.json') or
            identity.get('question_ids') != ids or identity.get('context') != context):
        raise ValueError('Baseline source identity mismatch')
    records = []
    for path in sorted((root/'records').glob('*.json')):
        record = json.loads(path.read_text())
        if path.stem != record.get('question_id') or path.stem not in ids:
            raise ValueError('Unknown baseline record')
        # Interrupted in-flight calls retain their evidence in the source; only
        # committed terminal answers are predictions.
        if record.get('status') == 'complete':
            records.append(record)
    return records, [str(manifest)]


def export(source, domain_data, root, context):
    source, domain_data, root = map(lambda p: Path(p).resolve(), (source, domain_data, root))
    mapping = prepare(source, domain_data)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'domain-export.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records, manifests = collect(root, source, context)
        # Scoring validates all record IDs, context, prompts, duplicates and mock flags.
        all_rows, all_prompts = load_subset(source)
        score(all_rows, all_prompts, records, context)
        by_id = {r['question_id']: r for r in records}
        report = dict(source=str(source), domain_data=str(domain_data), context=context,
                      source_manifests={p: sha256(p) for p in manifests}, groups={})
        for name, info in mapping['domains'].items():
            target = root/name
            (target/'records').mkdir(parents=True, exist_ok=True)
            selected = [by_id[qid] for qid in info['question_ids'] if qid in by_id]
            complete = len(selected) == info['count']
            suffix = '' if complete else '.partial'
            if not complete and (target/'metrics.json').exists():
                raise ValueError('Refusing to downgrade completed domain results')
            for record in selected:
                atomic_json(target/'records'/(record['question_id']+'.json'), record)
            write_jsonl(target/f'predictions{suffix}.jsonl', selected)
            gold, prompts = load_subset(domain_data/name)
            metrics = score(gold, prompts, selected, context)
            metrics.update(domain=name, complete=complete, source_run=str(root),
                           data_directory=str(domain_data/name),
                           predictions_sha256=sha256(target/f'predictions{suffix}.jsonl'))
            atomic_json(target/f'metrics{suffix}.json', metrics)
            progress = dict(expected=info['count'], received=len(selected), complete=complete,
                            categories=info['categories'])
            atomic_json(target/'progress.json', progress)
            report['groups'][name] = progress
        atomic_json(root/'domain-export.json', report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'export'))
    parser.add_argument('--source', required=True)
    parser.add_argument('--domain-data', required=True)
    parser.add_argument('--root')
    parser.add_argument('--context', choices=('tool_rollout', 'video_only'), default='tool_rollout')
    args = parser.parse_args()
    if args.command == 'export' and not args.root:
        parser.error('--root is required for export')
    result = (prepare(args.source, args.domain_data) if args.command == 'prepare' else
              export(args.source, args.domain_data, args.root, args.context))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
