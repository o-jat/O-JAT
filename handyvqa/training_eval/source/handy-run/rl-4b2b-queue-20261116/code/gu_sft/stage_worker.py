"""Run specialist queries for a shard, then general-model bridge queries."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import time
import traceback

from .rollout import atomic_json


class StageTimeout(BaseException):
    pass


@contextmanager
def item_environment(values):
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_batch(items, *, operations=None, singleton=None):
    if not items:
        return
    if operations is None:
        from . import tool_worker as operations
    if singleton is None:
        from qwen_manager import QwenSingleton as singleton
    config = items[0]['context']['config']
    if any(item['context']['config'] != config for item in items):
        raise ValueError('A stage batch must use one exact tool configuration')
    if len({item['response'] for item in items}) != len(items):
        raise ValueError('Duplicate stage response destination')
    results = {item['response']: dict(status='pending', active_seconds=0.0) for item in items}
    previous_model = os.environ.get('QWEN_MODEL_PATH')
    current_model = None
    singleton.release()
    try:
        for stage, model_key in [('track', 'track_model'), ('orchestrator', 'qwen_model')]:
            model = config[model_key]
            if current_model is not None and Path(current_model).resolve() != Path(model).resolve():
                singleton.release()
            current_model = model
            os.environ['QWEN_MODEL_PATH'] = model
            print(json.dumps(dict(event='stage_batch', stage=stage, model=model, questions=len(items))), flush=True)
            for item in items:
                result = results[item['response']]
                if result['status'] in ('complete', 'failed'):
                    continue
                context = item['context']
                remaining = item['budget_seconds'] - result['active_seconds']
                started = time.monotonic()
                old_handler = signal.getsignal(signal.SIGALRM)
                def expired(signum, frame):
                    raise StageTimeout()
                with item_environment(item['env']):
                    try:
                        if remaining <= 0:
                            raise StageTimeout()
                        signal.signal(signal.SIGALRM, expired)
                        signal.setitimer(signal.ITIMER_REAL, remaining)
                        if stage == 'track':
                            result['native'] = operations.track_native(
                                context['config'], context['state'], context['audit_path'])
                            result['status'] = 'native_complete'
                        else:
                            observation = operations.orchestrator_observation(**context, native=result.pop('native'))
                            result.update(status='complete', observation=observation)
                    except StageTimeout:
                        result.update(status='failed', error='Active stage execution budget exceeded',
                                      failure_kind='timeout', timeout_kind=item['timeout_kind'])
                        singleton.release()
                    except Exception as exc:
                        traceback.print_exc()
                        payload = operations.failure_payload(exc, [os.environ.get(key) for key in
                            ('HANDY_STATE_CHANGE_LOG_DIR', 'HANDY_VLM_LOG_DIR')])
                        if payload['failure_kind'] == 'response_format' and operations.continue_parse_failures():
                            result.update(status='complete', observation=dict(payload, status='failure'))
                        else:
                            result.update(status='failed', **payload)
                        # A failed GPU operation may leave cached state unusable.
                        singleton.release()
                    finally:
                        signal.setitimer(signal.ITIMER_REAL, 0)
                        signal.signal(signal.SIGALRM, old_handler)
                        result['active_seconds'] += time.monotonic()-started
                        result['last_stage'] = stage
                        atomic_json(item['response'], result)
                print(json.dumps(dict(event='stage_item', question_id=item['question_id'],
                    stage=stage, status=result['status'], active_seconds=result['active_seconds'])), flush=True)
    finally:
        singleton.release()
        if previous_model is None:
            os.environ.pop('QWEN_MODEL_PATH', None)
        else:
            os.environ['QWEN_MODEL_PATH'] = previous_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    args = parser.parse_args()
    run_batch(json.loads(Path(args.request).read_text())['items'])


if __name__ == '__main__':
    main()
