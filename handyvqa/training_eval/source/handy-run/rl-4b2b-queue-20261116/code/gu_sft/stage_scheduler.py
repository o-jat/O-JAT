"""One monotonic 3600-second deadline per question, including every tool wait."""
import copy
import json
import signal
import time
import uuid
from pathlib import Path

from .rollout import atomic_json, rollout, QuestionTimeout, RunInterrupted
from .tool_backend import ProcessToolBackend


def run_questions(args, rows, policy, config, out, records):
    if args.question_timeout_seconds != 3600:
        raise ValueError('Formal evaluation requires a 3600-second whole-question budget')
    for row in rows:
        started = time.monotonic()
        deadline = started + 3600
        directory = out / 'attempts' / row['question_id'] / uuid.uuid4().hex
        directory.mkdir(parents=True)
        backend = ProcessToolBackend(config, row, directory, args.tool_gpu)
        partial = dict({k: row[k] for k in ('question_id', 'input', 'instruction')},
            stage='answer', context='tool_rollout', trace=[], response='', valid=False,
            deadline_monotonic=deadline, started_monotonic=started)
        def checkpoint(value):
            nonlocal partial
            partial = copy.deepcopy(value)
            atomic_json(directory / 'partial-record.json', partial)
        def response(event):
            atomic_json(directory / f"policy-turn-{event['turn']:03d}.json", event)
        def expired(signum, frame):
            raise QuestionTimeout('Whole-question monotonic deadline exhausted')
        previous = signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, max(.001, deadline-time.monotonic()))
        interrupted = None
        try:
            with (directory / 'trace.jsonl').open('x') as stream:
                def event(value):
                    stream.write(json.dumps(value, ensure_ascii=True) + '\n')
                    stream.flush()
                result = rollout(row, policy, backend, args.max_turns, event, response,
                                 deadline=deadline, on_checkpoint=checkpoint)
        except QuestionTimeout as exc:
            result = dict(partial, error=str(exc), stop_reason='question_timeout', valid=False)
        except RunInterrupted as exc:
            result = dict(partial, error=str(exc), stop_reason='interrupted', valid=False)
            interrupted = exc
        except Exception as exc:
            result = dict(partial, error=f'{type(exc).__name__}: {exc}', stop_reason='sample_error', valid=False)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        result.update(elapsed_seconds=time.monotonic()-started, attempt_dir=str(directory),
                      timeout_clock='monotonic_wall', max_new_tokens=args.max_new_tokens)
        checkpoint(result)
        if interrupted is None:
            atomic_json(records / (row['question_id'] + '.json'), result)
        # Tool stdout/stderr, requests, responses, outputs, and partial trace live
        # outside work/ and survive cleanup. Preserve work for failed questions.
        if result.get('error') or any(e.get('failure_kind') in ('tool_timeout', 'segmentation')
                                     for e in result['trace']):
            backend.config = dict(backend.config, keep_artifacts=True)
        backend.close()
        print(json.dumps(dict(question_id=row['question_id'], stop_reason=result['stop_reason'],
                              elapsed_seconds=result['elapsed_seconds'])), flush=True)
        if interrupted:
            raise interrupted
