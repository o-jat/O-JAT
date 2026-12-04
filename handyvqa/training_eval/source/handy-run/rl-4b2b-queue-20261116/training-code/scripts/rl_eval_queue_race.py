"""Race SFT-runner RL evaluation routes using durable inference evidence."""
import argparse
from contextlib import contextmanager
import datetime
from functools import lru_cache
import fcntl
import json
import os
from pathlib import Path
import subprocess

from gu_sft.rollout import atomic_json, load_test_prompts, model_identity, parse_action, sha256


@contextmanager
def lock(campaign):
    with (Path(campaign) / 'race.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def configuration(campaign):
    return json.loads((Path(campaign) / 'campaign.json').read_text())


def winner(campaign):
    path = Path(campaign) / 'winner.json'
    return json.loads(path.read_text()) if path.exists() else None


def eligible(campaign, route):
    cfg = configuration(campaign)
    if route not in cfg['routes']:
        raise ValueError('Unregistered RL evaluation route')
    proof = winner(campaign)
    return proof is None or proof['route'] == route


@lru_cache(maxsize=4)
def expected_identity(campaign):
    ready = json.loads((Path(campaign) / 'ready.json').read_text())
    config = ready['config']
    source = Path(ready['source'])
    return dict(model=model_identity(config['MODEL_PATH']),
                prompts_sha256=sha256(Path(config['TEST_DIR']) / 'test_prompts.jsonl'),
                code_sha256={name: sha256(source / 'gu_sft' / name) for name in
                    ('rollout.py', 'tool_backend.py', 'tool_worker.py', 'vision.py', 'infer.py', 'data.py')},
                tools_config=json.loads(Path(config['TOOLS_CONFIG']).read_text())), \
           {r['question_id']: r for r in load_test_prompts(config['TEST_DIR'])}


def healthy_results(campaign, route):
    """Use public prompts, raw responses and provenance; never open answer keys."""
    cfg = configuration(campaign)
    root = Path(cfg['routes'][route]['root']).resolve()
    expected, prompts = expected_identity(str(Path(campaign).resolve()))
    healthy = []
    seen = set()
    for manifest in sorted(root.glob('shard-*/run.json')):
        identity = json.loads(manifest.read_text())
        if any(identity.get(key) != value for key, value in expected.items()):
            raise ValueError('Evaluation route model/data/code/config differs from shared snapshot')
        for path in sorted((manifest.parent / 'records').glob('*.json')):
            try:
                record = json.loads(path.read_text())
                qid = record['question_id']
                prompt = prompts[qid]
                if (qid in seen or qid not in identity['question_ids'] or path.stem != qid
                        or record.get('simulation_only') or record.get('valid') is not True
                        or record.get('stop_reason') != 'final_answer' or record.get('error')
                        or record.get('stage') != 'answer' or record.get('context') != 'tool_rollout'
                        or any(record.get(k) != prompt[k] for k in ('input', 'instruction'))):
                    continue
                seen.add(qid)
                trace = record['trace']
                if not trace or any('generation_error' in e or
                        ('tool_error' in e and e.get('failure_kind') != 'response_format') for e in trace):
                    continue
                kind, answer = parse_action(record['response'], len(prompt['options']))
                final = trace[-1]
                if (kind != 'answer' or answer != record.get('prediction')
                        or final['response'] != record['response'] or final['action'] != answer):
                    continue
                attempt = Path(record['attempt_dir']).resolve()
                if not attempt.is_relative_to(root / 'attempts' / qid):
                    continue
                journal = attempt / f'policy-turn-{final["turn"]:03d}.json'
                raw = json.loads(journal.read_text())
                if raw['response'] != record['response'] or raw['turn'] != final['turn']:
                    continue
                healthy.append(dict(question_id=qid, record=str(path), record_sha256=sha256(path),
                                    raw_response=str(journal), raw_sha256=sha256(journal)))
            except (ValueError, TypeError, KeyError, AttributeError, OSError):
                # A failed/malformed sample cannot cancel backups or stop its peers.
                continue
    return healthy


def active_jobs(ids):
    if not ids:
        return []
    reply = subprocess.run(['squeue', '-h', '--user=' + str(os.getuid()), '-o', '%F'],
                           check=True, capture_output=True, text=True, timeout=30)
    return sorted(set(reply.stdout.split()).intersection(ids))


def enforce_winner(campaign):
    cfg = configuration(campaign)
    proof = winner(campaign)
    if proof is None:
        return False
    route = proof['route']
    if route not in cfg['routes'] or len(proof['healthy_results']) < cfg['min_successful_samples']:
        raise ValueError('Invalid RL evaluation winner proof')
    for item in proof['healthy_results']:
        if sha256(item['record']) != item['record_sha256'] or sha256(item['raw_response']) != item['raw_sha256']:
            raise ValueError('Winner evidence changed; leaving competing arrays intact')
    applied = dict(route=route, concurrency=cfg['concurrency'],
                   jobs={name: settings['jobs'] for name, settings in cfg['routes'].items()})
    applied_path = Path(campaign) / 'enforced.json'
    if applied_path.exists() and json.loads(applied_path.read_text()) == applied:
        return True
    loser_ids = [job for name, settings in cfg['routes'].items() if name != route for job in settings['jobs']]
    losers = active_jobs(loser_ids)
    if losers:
        reply = subprocess.run(['scancel', '--quiet', *losers], capture_output=True, text=True, timeout=30)
        if reply.returncode and active_jobs(losers):
            raise RuntimeError('Could not cancel competing RL evaluation arrays: ' + reply.stderr)
    for job in active_jobs(cfg['routes'][route]['jobs']):
        subprocess.run(['scontrol', 'update', 'JobId=' + job,
                        'ArrayTaskThrottle=' + str(cfg['concurrency'])],
                       check=True, capture_output=True, text=True, timeout=30)
    atomic_json(applied_path, applied)
    return True


def confirm(campaign, route):
    campaign = Path(campaign).resolve()
    cfg = configuration(campaign)
    if route not in cfg['routes']:
        raise ValueError('Unregistered RL evaluation route')
    if winner(campaign) is None:
        evidence = healthy_results(campaign, route)
        if len(evidence) < cfg['min_successful_samples']:
            return False
        with lock(campaign):
            if winner(campaign) is None:
                atomic_json(campaign / 'winner.json', dict(version=1, route=route,
                    confirmed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    healthy_results=evidence[:cfg['min_successful_samples']],
                    rule='Three durable valid final responses with matching raw journals and run identity; correctness unused'))
    enforce_winner(campaign)
    return winner(campaign)['route'] == route


def complete(campaign, route):
    cfg = configuration(campaign)
    root = Path(cfg['routes'][route]['root'])
    planned, completed = set(), set()
    for manifest in root.glob('shard-*/run.json'):
        ids = set(json.loads(manifest.read_text())['question_ids'])
        if planned.intersection(ids):
            return False
        planned.update(ids)
        for path in (manifest.parent / 'records').glob('*.json'):
            record = json.loads(path.read_text())
            if record.get('question_id') in ids and path.stem == record['question_id']:
                completed.add(record['question_id'])
    _, prompts = expected_identity(str(Path(campaign).resolve()))
    return planned == completed == set(prompts)


def select_config(campaign):
    """Score the winner, or the first complete route if none proved healthy."""
    cfg = configuration(campaign)
    proof = winner(campaign)
    routes = [proof['route']] if proof else list(cfg['routes'])
    for route in routes:
        if complete(campaign, route):
            atomic_json(Path(campaign) / 'selected.json', dict(route=route, health_confirmed=proof is not None,
                        root=cfg['routes'][route]['root']))
            return str(Path(campaign) / 'routes' / route / 'evaluation.env')
    raise ValueError('Evaluation has missing records; resume unfinished shards before merging')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('eligible', 'confirm', 'select'))
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--route')
    args = parser.parse_args()
    if args.command == 'eligible':
        raise SystemExit(0 if eligible(args.campaign, args.route) else 99)
    if args.command == 'confirm':
        confirm(args.campaign, args.route)
    if args.command == 'select':
        print(select_config(args.campaign))


if __name__ == '__main__':
    main()
