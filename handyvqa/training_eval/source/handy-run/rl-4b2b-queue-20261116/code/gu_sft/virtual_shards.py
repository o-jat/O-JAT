"""Run bounded virtual shards in one allocation with one resident policy model."""
import time

from .rollout import atomic_json


def run_virtual_shards(args, rows, load_policy, config, out, records, remaining, *, run_shard=None):
    if args.virtual_shard_size < 1:
        raise ValueError('Virtual shard size must be positive')
    if run_shard is None:
        from .stage_scheduler import run_questions as run_shard
    progress_dir = out/'virtual-shards'
    progress_dir.mkdir(exist_ok=True)
    policy = None
    started = time.monotonic()
    for offset in range(0, len(rows), args.virtual_shard_size):
        group = rows[offset:offset+args.virtual_shard_size]
        index = offset//args.virtual_shard_size
        path = progress_dir/f'{index:05d}.json'
        planned = [row['question_id'] for row in group]
        work = []
        imported = []
        for row in group:
            record = records/(row['question_id']+'.json')
            if record.exists():
                continue
            external = remaining.external(row) if remaining is not None else None
            if external is not None:
                atomic_json(record, external)
                imported.append(row['question_id'])
            else:
                work.append(row)
        def save(status):
            completed = [qid for qid in planned if (records/(qid+'.json')).is_file()]
            atomic_json(path, dict(index=index, virtual_shard_size=args.virtual_shard_size,
                question_ids=planned, attempted_ids=[row['question_id'] for row in work],
                imported_from_array=imported, completed_ids=completed,
                complete=len(completed)==len(planned), status=status))
            return len(completed)==len(planned)
        if not work:
            save('complete')
            continue
        if args.max_wall_seconds and time.monotonic()-started+args.question_timeout_seconds >= args.max_wall_seconds:
            save('wall_budget_reached')
            return
        save('running')
        try:
            if policy is None:
                policy = load_policy()
                print('Loaded policy once for all virtual shards.', flush=True)
            print(f'Virtual shard {index}: {len(work)} unfinished questions (limit {args.virtual_shard_size}).', flush=True)
            run_shard(args, work, policy, config, out, records)
        except BaseException:
            save('interrupted_or_failed')
            raise
        if not save('complete' if all((records/(qid+'.json')).is_file() for qid in planned) else 'partial'):
            # A scheduler wall-budget stop must not start a later virtual shard.
            return
