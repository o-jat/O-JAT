"""Outcome-blind category deficit selection using the existing question claims."""
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import os
import time
import uuid


def membership_hash(rows):
    pairs = sorted((r['question_id'], r['question_type']) for r in rows)
    return hashlib.sha256(json.dumps(pairs, separators=(',', ':')).encode()).hexdigest()


def candidate_order(rows, seed):
    return sorted(rows, key=lambda r: hashlib.sha256(
        (seed + ':' + r['question_id']).encode()).hexdigest())


def next_category(target, projected, available):
    # Integer arithmetic: largest absolute shortfall after adding one question.
    total = sum(target.values())
    n = sum(projected.values()) + 1
    return max((c for c, ids in available.items() if ids),
               key=lambda c: (target[c] * n - projected[c] * total, c))


def horizon_category(assignment, progress, available, target):
    quotas = assignment['new_sample_quotas']
    eligible = [c for c, q in quotas.items() if progress[c] < q and available.get(c)]
    if not eligible:
        return None
    unseen = [c for c in eligible if progress[c] == 0]
    if unseen:
        baseline = assignment['baseline_category_counts']
        return min(unseen, key=lambda c: (baseline.get(c, 0) / target[c], c))
    total = sum(quotas.values())
    admitted = sum(min(progress[c], q) for c, q in quotas.items())
    return max(eligible, key=lambda c: (quotas[c] * (admitted + 1) - progress[c] * total, c))


def balanced_claim(rows, label, count, config_hash, root, complete, lock, read, atomic):
    folder = root / 'results' / label
    (folder / 'records').mkdir(parents=True, exist_ok=True)
    selected, handles = [], []
    # All revised dispatchers serialize selection per model. Question locks
    # remain the execution authority, including for older in-flight workers.
    with (folder / 'selection.lock').open('a+') as transaction:
        fcntl.flock(transaction, fcntl.LOCK_EX)
        policy = read(root / 'selection-policy.json')
        if (policy['mode'] != 'category_deficit' or policy['config_hash'] != config_hash
                or policy['membership_sha256'] != membership_hash(rows)):
            raise ValueError('Category selection policy provenance mismatch')
        target = Counter(r['question_type'] for r in rows)
        if dict(target) != policy['category_counts']:
            raise ValueError('Category selection population mismatch')
        horizon_path = root / 'allocation-selection.json'
        horizon = read(horizon_path) if horizon_path.exists() else {}
        assignment = horizon.get('jobs', {}).get(os.environ.get('SLURM_JOB_ID'))
        baseline = set()
        progress = Counter()
        if assignment:
            baseline = set(assignment['baseline_ids'])
            categories = {r['question_id']: r['question_type'] for r in rows}
            quotas = assignment['new_sample_quotas']
            if (assignment['model_label'] != label or horizon['config_hash'] != config_hash
                    or horizon['membership_sha256'] != membership_hash(rows)
                    or not baseline <= set(categories)
                    or set(quotas) != set(target)
                    or any(not isinstance(q, int) or q < 0 for q in quotas.values())
                    or Counter(categories[q] for q in baseline) != Counter(assignment['baseline_category_counts'])):
                raise ValueError('Allocation horizon selection provenance mismatch')
        completed, active = Counter(), Counter()
        available = defaultdict(list)
        try:
            for row in candidate_order(rows, policy['seed']):
                qid, category = row['question_id'], row['question_type']
                record = folder / 'records' / (qid + '.json')
                if complete(record, qid, label, config_hash):
                    completed[category] += 1
                    if assignment and qid not in baseline:progress[category] += 1
                    continue
                probe = lock(folder / 'locks' / (qid + '.lock'))
                if probe is None:
                    active[category] += 1
                    if assignment and qid not in baseline:progress[category] += 1
                    continue
                probe.close()
                available[category].append(qid)
            projected = completed + active
            before = dict(projected)
            horizon_before = dict(progress)
            while len(selected) < count and any(available.values()):
                category = horizon_category(assignment, progress, available, target) if assignment else None
                if category is None:category = next_category(target, projected, available)
                qid = available[category].pop(0)
                handle = lock(folder / 'locks' / (qid + '.lock'))
                if handle is None:
                    projected[category] += 1
                    if assignment and qid not in baseline:progress[category] += 1
                    continue
                try:
                    committed = complete(folder / 'records' / (qid + '.json'), qid, label, config_hash)
                except BaseException:
                    handle.close()
                    raise
                if committed:
                    handle.close()
                    projected[category] += 1
                    if assignment and qid not in baseline:progress[category] += 1
                    continue
                selected.append(qid)
                handles.append(handle)
                projected[category] += 1
                if assignment and qid not in baseline:progress[category] += 1
            if selected:
                atomic(folder / 'selection-decisions' / (uuid.uuid4().hex + '.json'),
                       dict(model_label=label, config_hash=config_hash,
                            policy_sha256=hashlib.sha256((root/'selection-policy.json').read_bytes()).hexdigest(),
                            created_unix=time.time(), question_ids=selected,
                            target_counts=dict(target), completed_counts=dict(completed),
                            already_claimed_counts=dict(active), projected_before=before,
                            projected_after=dict(projected),
                            allocation_horizon=(dict(job=os.environ.get('SLURM_JOB_ID'),
                                policy_sha256=hashlib.sha256((root/'allocation-selection.json').read_bytes()).hexdigest(),
                                quotas=assignment['new_sample_quotas'], admitted_before=horizon_before,
                                admitted_after=dict(progress)) if assignment else None)))
            return selected, handles
        except BaseException:
            for handle in handles:
                handle.close()
            raise
