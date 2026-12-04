"""Durable call timings. Tools and model startup never enter orchestrator totals."""
import json
import os
from pathlib import Path
import time
import uuid

SCHEMA = 'orchestrator_calls_v1'


def _save(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def timed_call(function, *args, latency_dir, latency_metadata, **kwargs):
    """Time a synchronous policy/API call, including retries, excluding log I/O.

    A start marker survives SIGKILL; incomplete calls are never reported as zero.
    Unique files allow native workers to share an attempt without log collisions.
    """
    directory = Path(latency_dir)
    directory.mkdir(parents=True, exist_ok=True)
    event = dict(latency_metadata, schema=SCHEMA, call_id=uuid.uuid4().hex,
                 status='started', started_unix_seconds=time.time())
    path = directory / (event['call_id'] + '.json')
    _save(path, event)
    started = time.perf_counter()
    try:
        result = function(*args, **kwargs)
    except BaseException as exc:
        seconds = time.perf_counter() - started
        event.update(seconds=seconds, status='error' if isinstance(exc, Exception) else 'interrupted',
                     error_type=type(exc).__name__)
        raise
    else:
        event.update(seconds=time.perf_counter() - started, status='completed')
        return result
    finally:
        _save(path, event)


def summarize(directory):
    events = [json.loads(p.read_text()) for p in sorted(Path(directory).glob('*.json'))]
    incomplete = sum(e['status'] in {'started', 'interrupted'} for e in events)
    orchestrator = [e for e in events if e['role'] == 'orchestrator']
    measured = sum(e.get('seconds', 0.0) for e in orchestrator)
    by_name = {}
    for event in orchestrator:
        name = event['name']
        by_name[name] = by_name.get(name, 0.0) + event.get('seconds', 0.0)
    return dict(schema=SCHEMA, measurement_complete=not incomplete,
                orchestrator_seconds=measured if not incomplete else None,
                measured_orchestrator_seconds=measured,
                orchestrator_calls=len(orchestrator), incomplete_calls=incomplete,
                tool_vlm_seconds=sum(e.get('seconds', 0.0) for e in events if e['role'] == 'tool'),
                orchestrator_seconds_by_name=by_name,
                event_directory=str(directory),
                definition='Sum of synchronous orchestrator generation-call wall times; includes '
                           'request/input preparation inside the call and retries; excludes tool '
                           'execution, model startup, orchestration bookkeeping and log I/O.')
