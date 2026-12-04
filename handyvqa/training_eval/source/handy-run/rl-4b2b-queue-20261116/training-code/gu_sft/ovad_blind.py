"""Prepare and execute O-VAD blind inference; this module never loads an answer key."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

MODEL = 'Qwen/Qwen3-VL-32B-Instruct'
PUBLIC_FIELDS = {'question_id', 'question_type', 'video_id', 'input', 'question', 'options'}
CATEGORIES = {'action', 'process', 'location', 'state', 'parts', 'objects'}
TERMINAL = {'answered', 'abstained', 'failed', 'timeout'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def read_rows(path, expected=545):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    seen = set()
    for row in rows:
        if set(row) != PUBLIC_FIELDS:
            raise ValueError('Inference input must contain only the public fields')
        qid = row['question_id']
        if not isinstance(qid, str) or not re.fullmatch(r'[a-z]+_[0-9]+', qid) or qid in seen:
            raise ValueError('Invalid or duplicate question ID')
        seen.add(qid)
        if (row['question_type'] not in CATEGORIES or not isinstance(row['question'], str)
                or not row['question'].strip() or not isinstance(row['options'], list)
                or len(row['options']) < 2 or any(not isinstance(x, str) or not x.strip() for x in row['options'])):
            raise ValueError('Invalid public question/options')
        if not Path(row['input']).is_absolute() or not Path(row['input']).is_file():
            raise ValueError('Missing absolute media path')
    if len(rows) != expected:
        raise ValueError(f'Expected {expected} questions, received {len(rows)}')
    return rows


def validate_record(record, row):
    if record['question_id'] != row['question_id'] or record.get('status') not in TERMINAL:
        raise ValueError('Invalid terminal prediction')
    if record['question_type'] != row['question_type']:
        raise ValueError('Prediction category mismatch')
    if record['status'] in {'answered', 'abstained'}:
        answer = record.get('answer')
        if answer is not None and (type(answer) is not int or not 0 <= answer < len(row['options'])):
            raise ValueError('Answer index is outside original options')
        if (record['status'] == 'answered') != (answer is not None):
            raise ValueError('Answer and status disagree')
        confidence = record.get('confidence')
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError('Invalid confidence')
        if not isinstance(record.get('report'), str) or not record['report'].strip():
            raise ValueError('Missing evidence report')
        if record.get('native_tracking_completed') is not True or record.get('private_supervision_used') is not False:
            raise ValueError('Blind native tracking was not completed')
    elif record.get('answer') is not None:
        raise ValueError('Failed predictions must not contain an answer')


def code_files(source):
    files = list(Path(__file__).parent.glob('ovad_*.py'))
    for path in Path(source).rglob('*.py'):
        if not set(path.relative_to(source).parts) & {'thirdparty', '.git', 'exports', 'tests', '.workers'}:
            files.append(path)
    return {str(p.resolve()): sha(p) for p in sorted(files)}


def verify_plan(plan):
    for path, expected in plan['code_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Source changed after preparation: ' + path)
    if sha(plan['questions']) != plan['questions_sha256'] or sha(plan['native_config']) != plan['native_config_sha256']:
        raise ValueError('Inference inputs or configuration changed')


def prepare(args):
    cfg = json.loads(Path(args.config).read_text())
    rows = read_rows(cfg['questions'])
    root = Path(args.root).resolve()
    if root.exists():
        raise FileExistsError('Use a fresh run directory: ' + str(root))
    root.mkdir(parents=True)
    native = cfg['source']
    if not (Path(native) / 'task_runtime.py').is_file():
        raise ValueError('Missing transferred source')
    items = [dict(row, video_sha256=sha(row['input'])) for row in rows]
    # Public IDs alone choose six pilots; no key or accepted-answer count is read.
    pilot = [min(r['question_id'] for r in rows if r['question_type'] == category) for category in sorted(CATEGORIES)]
    shards = [[r['question_id'] for r in items[i:i+5]] for i in range(0, len(items), 5)]
    plan = dict(**cfg, root=str(root), model=MODEL, method='native_ovad_fixed_stages',
                protocol='grounding -> native tracking -> structured state -> answer',
                total=len(rows), categories=dict(Counter(r['question_type'] for r in rows)),
                questions_sha256=sha(cfg['questions']), native_config_sha256=sha(cfg['native_config']),
                code_sha256=code_files(native), items=items, pilot_ids=pilot, shards=shards,
                image_max_edge=512, do_sample=False, precision='bf16',
                response_protocol='handyvqa_json_v2', max_observation_attempts=2,
                failures_in_denominator=True, scoring='separate_process_after_frozen_predictions',
                source_archive_sha256='dc92bcbabb1992a98e4489ed68812cbe2b4a5eb6772b4abdb018c3990a17165a')
    save(root / 'plan.json', plan)
    print(json.dumps(dict(root=str(root), questions=len(rows), shards=len(shards), pilot_ids=pilot)), flush=True)


def run(args):
    from .ovad_native import install_label_guard
    install_label_guard()
    root = Path(args.root).resolve()
    plan = json.loads((root / 'plan.json').read_text())
    verify_plan(plan)
    ids = plan['pilot_ids'] if args.pilot else plan['shards'][args.shard]
    selected = [r for r in plan['items'] if r['question_id'] in ids]
    out = root / ('pilot' if args.pilot else f'shards/{args.shard:03d}')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_selected(args, root, plan, selected, out)


def _run_selected(args, root, plan, selected, out):
    vendor = Path(plan['thirdparty'])
    env = dict(os.environ, OVAD_BLIND_REQUIRED='1', OVAD_VLM_MODEL=MODEL,
               OVAD_VLM_BASE_URL=args.endpoint, OVAD_VLM_BACKBONE='qwen', OPENAI_API_KEY='EMPTY',
               OVAD_SAM3_CHECKPOINT=plan['sam3_checkpoint'],
               PYTHONPATH=os.pathsep.join([plan['source'], str(Path(__file__).resolve().parents[1]),
                   str(vendor/'detectron2'), str(vendor/'sam2'), str(vendor/'sam3')]),
               PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    records = []
    for item in selected:
        qid = item['question_id']
        record_path = out / 'records' / (qid + '.json')
        if record_path.exists():
            try:
                record = json.loads(record_path.read_text())
                validate_record(record, item)
                json.dumps(record,allow_nan=False)
            except (ValueError,TypeError,KeyError,RecursionError) as exc:
                # Preserve malformed per-sample output and continue the batch.
                archive=record_path.with_suffix(f'.invalid-{time.time_ns()}.txt')
                os.replace(record_path,archive)
                record=dict(question_id=qid,question_type=item['question_type'],
                    video_sha256=item['video_sha256'],model=MODEL,status='failed',answer=None,
                    error=f'Invalid saved result: {type(exc).__name__}: {exc}',invalid_result=str(archive))
                save(record_path,record)
            records.append(record)
            _notify_queue_race(root)
            continue
        # Never load a partial attempt or native cache from any earlier execution.
        attempts = out / 'samples' / qid
        attempts.mkdir(parents=True, exist_ok=True)
        attempt = attempts / f'attempt-{time.time_ns()}'
        item_path = attempts / 'input.json'
        save(item_path, item)
        started = time.monotonic()
        with (attempts / f'{attempt.name}.log').open('w') as stream:
            proc = subprocess.Popen([plan['worker_python'], '-m', 'gu_sft.ovad_native',
                '--source', plan['source'], '--config', plan['native_config'], '--item', str(item_path),
                '--output', str(attempt)], env=env, cwd=plan['source'], stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=plan['question_timeout_seconds'])
                if code == 0:
                    record = json.loads((attempt / 'result.json').read_text())
                else:
                    record = dict(status='failed', answer=None, error=f'Native worker exited {code}')
                    failure = attempt / 'worker-failure.json'
                    if failure.exists():
                        record['observation_failure'] = json.loads(failure.read_text())
                        record['error'] = record['observation_failure']['error_message']
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                record = dict(status='timeout', answer=None, error='Question time limit exceeded')
            except (OSError,ValueError,TypeError,KeyError,RecursionError) as exc:
                proc.wait()
                record=dict(status='failed',answer=None,
                    error=f'Invalid worker result: {type(exc).__name__}: {exc}')
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
        if not isinstance(record,dict):
            save(attempt/'invalid-result.json',dict(raw_repr=repr(record)))
            record=dict(status='failed',answer=None,error='Worker result is not a JSON object')
        record.update(question_id=qid, question_type=item['question_type'], video_sha256=item['video_sha256'],
                      elapsed_seconds=time.monotonic()-started, evidence_dir=str(attempt), model=MODEL)
        try:
            validate_record(record, item)
            json.dumps(record,allow_nan=False)
        except (ValueError,TypeError,KeyError,RecursionError) as exc:
            save(attempt/'invalid-result.json',dict(raw_repr=repr(record)))
            record=dict(question_id=qid,question_type=item['question_type'],
                video_sha256=item['video_sha256'],model=MODEL,status='failed',answer=None,
                elapsed_seconds=time.monotonic()-started,evidence_dir=str(attempt),
                error=f'Invalid worker result schema: {type(exc).__name__}: {exc}')
        save(record_path, record)  # Terminal prediction is committed without loading labels.
        records.append(record)
        save(out / 'progress.json', dict(completed=len(records), total=len(selected),
             status_counts=dict(Counter(r['status'] for r in records))))
        print(json.dumps(dict(question_id=qid, status=record['status'], seconds=record['elapsed_seconds'])), flush=True)
        _notify_queue_race(root)
    if args.pilot:
        passed = all(r['status'] in {'answered', 'abstained'} for r in records)
        save(root / 'pilot-result.json', dict(passed=passed, count=len(records),
                 failed_questions=[r['question_id'] for r in records if r['status'] not in {'answered', 'abstained'}],
            tracking_complete=sum(r.get('native_tracking_completed', False) for r in records)))
        if not passed:
            raise RuntimeError('Pilot failed; formal evaluation must not be submitted')
    else:
        save(out / 'complete.json', dict(complete=True, count=len(records)))


def _notify_queue_race(root):
    campaign=os.environ.get('OVAD_CAMPAIGN')
    route=os.environ.get('OVAD_ROUTE')
    if not campaign or not route:
        return
    try:
        from scripts.ovad_queue_race import confirm
        confirm(Path(campaign),route)
    except Exception as exc:
        # A scheduler RPC failure must not discard a completed prediction or
        # abort the shard. The next saved sample and watcher retry queue control.
        print(f'OVAD_QUEUE_CONTROL_RETRY: {type(exc).__name__}: {exc}',flush=True)


def merge(root):
    root = Path(root)
    plan = json.loads((root/'plan.json').read_text())
    verify_plan(plan)
    expected = {r['question_id']: r for r in plan['items']}
    records = {}
    for path in sorted((root/'shards').glob('*/records/*.json')):
        record = json.loads(path.read_text())
        qid = record['question_id']
        if qid in records or qid not in expected:
            raise ValueError('Unexpected or duplicate saved prediction ID')
        validate_record(record, expected[qid])
        records[qid] = record
    if set(records) != set(expected):
        raise ValueError(f'Predictions incomplete: {len(records)}/{len(expected)}')
    target = root/'predictions.jsonl'
    if target.exists():
        raise FileExistsError('Frozen predictions already exist')
    text = ''.join(json.dumps(records[r['question_id']], allow_nan=False) + '\n' for r in plan['items'])
    temp = target.with_suffix('.tmp'); temp.write_text(text); os.replace(temp, target)
    target.chmod(0o444)
    save(root/'predictions.frozen.json', dict(total=len(records), sha256=sha(target),
         status_counts=dict(Counter(r['status'] for r in records.values())), frozen_at=time.time()))
    print(f'Frozen {len(records)} predictions: {target}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare'); q.add_argument('--config', required=True); q.add_argument('--root', required=True)
    q = sub.add_parser('run'); q.add_argument('--root', required=True); q.add_argument('--endpoint', required=True)
    q.add_argument('--pilot', action='store_true'); q.add_argument('--shard', type=int, default=0)
    q = sub.add_parser('merge'); q.add_argument('--root', required=True)
    args = p.parse_args()
    if args.command == 'prepare': prepare(args)
    elif args.command == 'run': run(args)
    else: merge(args.root)


if __name__ == '__main__':
    main()
