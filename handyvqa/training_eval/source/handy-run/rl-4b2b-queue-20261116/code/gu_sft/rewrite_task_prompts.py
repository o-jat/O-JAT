"""Create a new HanDyVQA data version with the shared task instruction.

Existing data, model artifacts, responses and run manifests are never rewritten.
Media stay referenced in place. Run as python -m gu_sft.rewrite_task_prompts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from .task_prompt import TASK_INSTRUCTION, TASK_INSTRUCTION_SHA256, rewrite_instruction


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rewrite_bundle(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((source/'preparation.json').read_text())
    # Verify recorded file hashes before deriving a new version. Training
    # preparation manifests use bare split names; eval manifests use filenames.
    for name, expected in manifest.get('output_sha256', {}).items():
        path = source/name
        if not path.is_file():
            path = source/(name+'.jsonl')
        if digest(path) != expected:
            raise ValueError(f'Source checksum mismatch: {path}')
    if 'combined_training_sha256' in manifest:
        if digest(source/'train.jsonl') != manifest['combined_training_sha256']:
            raise ValueError('Source combined training checksum mismatch')
    output.parent.mkdir(parents=True, exist_ok=True)
    changed = {}
    originals = {p.name: digest(p) for p in source.iterdir() if p.is_file()}
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary)/'bundle'
        staging.mkdir()
        for path in sorted(source.iterdir()):
            if not path.is_file() or path.name == 'preparation.json':
                continue
            target = staging/path.name
            count = 0
            if path.suffix == '.jsonl':
                rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            elif path.name == 'train-filtered.json':
                rows = json.loads(path.read_text())
            else:
                shutil.copyfile(path, target)
                continue
            for row in rows:
                if 'instruction' in row:
                    row['instruction'] = rewrite_instruction(row['instruction'])
                    count += 1
            if not count:
                shutil.copyfile(path, target)
                continue
            if path.suffix == '.jsonl':
                target.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
            else:
                target.write_text(json.dumps(rows, ensure_ascii=False)+'\n')
            changed[path.name] = count
        if not changed:
            raise ValueError('No training/evaluation instructions found')
        for name in manifest.get('output_sha256', {}):
            path = staging/name
            if not path.is_file():
                path = staging/(name+'.jsonl')
            manifest['output_sha256'][name] = digest(path)
        if 'combined_training_sha256' in manifest:
            manifest['combined_training_data'] = str(output/'train.jsonl')
            manifest['combined_training_sha256'] = digest(staging/'train.jsonl')
        manifest.update(task_instruction=TASK_INSTRUCTION,
                        task_instruction_sha256=TASK_INSTRUCTION_SHA256,
                        prompt_migration=dict(source=str(source), source_files_sha256=originals,
                                              rewritten_rows=changed,
                                              scope='Only instruction prefixes; all other row fields preserved',
                                              historical_metadata='Other inherited provenance describes the source preparation'))
        (staging/'preparation.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
        if originals != {name: digest(source/name) for name in originals}:
            raise ValueError('Source changed during prompt migration')
        staging.rename(output)
    return dict(source=str(source), output=str(output), rewritten_rows=changed,
                task_instruction_sha256=TASK_INSTRUCTION_SHA256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(rewrite_bundle(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
