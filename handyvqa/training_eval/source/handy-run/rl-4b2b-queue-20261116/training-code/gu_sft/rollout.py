"""Autonomous HanDyVQA policy/tool loop, using the SFT chat and vision pipeline."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import time
import uuid

from .data import question_options, parse_action
from .infer import encode_prompt, read_prompts, visual_settings
from .vision import make_frame_loader, processor_image_kwargs


class RunInterrupted(BaseException):
    """Scheduler interruption: preserve completed records and retry this question."""


class QuestionTimeout(BaseException):
    """An explicit evaluation budget expired, not a recoverable tool error."""


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('x') as f:
        # Escape lone surrogates too: a malformed model string must remain
        # journalable before the strict response parser rejects it.
        json.dump(value, f, ensure_ascii=True, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def observation_text(value):
    # Escape delimiters inside tool text, keeping one environment-owned envelope.
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    return '<information>' + text.replace('<', '\\u003c').replace('>', '\\u003e') + '</information>'


def rollout(row, generate, backend, max_turns=8, on_event=None, on_response=None):
    if row.get('history') != [] or max_turns < 1:
        raise ValueError('Rollout requires empty initial history and a positive turn limit')
    options = question_options(row)
    if not options:
        raise ValueError('Missing question options')
    prompt = copy.deepcopy(row)
    trace = []
    record = {k: row[k] for k in ('question_id', 'question_type', 'video_id', 'narration_uid',
                                  'input', 'instruction') if k in row}
    record.update(stage='answer', context='tool_rollout', response='', valid=False, trace=trace)
    for turn in range(1, max_turns + 1):
        event = dict(turn=turn)
        started = time.monotonic()
        try:
            text = generate(prompt)
        except Exception as exc:
            record.update(error=f'Generation failed: {type(exc).__name__}: {exc}', stop_reason='generation_error')
            event['generation_error'] = record['error']
            trace.append(event)
            if on_event:
                on_event(event)
            return record
        event['generation_seconds'] = time.monotonic() - started
        event['response'] = text
        if on_response:
            # Commit generation before parsing or a tool call can fail/interrupt.
            on_response(dict(event))
        try:
            kind, action = parse_action(text, len(options))
        except (ValueError, TypeError) as exc:
            event['format_error'] = str(exc)
            event.update(status='failure', failure_kind='response_format')
            observation = {'error': str(exc)}
        else:
            event['action'] = action
            if kind == 'answer':
                record.update(response=text, prediction=action, valid=True, stop_reason='final_answer')
                trace.append(event)
                if on_event:
                    on_event(event)
                return record
            try:
                tool_started = time.monotonic()
                observation = backend.call(action['name'], action['arguments'])
                if observation is None:
                    raise ValueError('Tool returned no observation')
                # Validate serializability before extending conversation history.
                observation_text(observation)
                if isinstance(observation, dict):
                    failures = list(observation.get('parse_failures', []))
                    if observation.get('status') == 'failure' and observation.get('failure_kind') == 'response_format':
                        failures.append(observation)
                    if failures:
                        event.update(status='failure', failure_kind='response_format', parse_failures=failures)
            except Exception as exc:
                event['tool_error'] = f'{type(exc).__name__}: {exc}'
                event['failure_kind'] = getattr(exc, 'failure_kind', 'execution')
                if event['failure_kind'] == 'response_format':
                    event['diagnostics'] = getattr(exc, 'diagnostics', [])
                    observation = dict(status='failure', failure_kind='response_format',
                                       error=event['tool_error'], diagnostics=event['diagnostics'])
                    event['status'] = 'failure'
                else:
                    observation = {'error': event['tool_error']}
            finally:
                event['tool_seconds'] = time.monotonic() - tool_started
        observation = observation_text(observation)
        event['observation'] = observation
        trace.append(event)
        if on_event:
            on_event(event)
        prompt['history'].append([text, observation])
    record.update(error=f'No valid final answer within {max_turns} turns', stop_reason='turn_limit')
    return record


def load_test_prompts(test_dir):
    root = Path(test_dir)
    manifest = json.loads((root / 'preparation.json').read_text())
    if manifest.get('status') != 'complete' or manifest.get('subset') not in ('single_answer_only','all_answers'):
        raise ValueError('Use a completed evaluation bundle with an explicit answer-selection policy')
    if sha256(root / 'test_prompts.jsonl') != manifest['output_sha256']['test_prompts.jsonl']:
        raise ValueError('Prompt checksum mismatch')
    rows = read_prompts(root / 'test_prompts.jsonl', stage='all', check_media=True)
    allowed = {'question_id', 'question_type', 'video_id', 'narration_uid', 'system', 'instruction',
               'input', 'options', 'history', '_source', '_stage'}
    ids = set()
    for row in rows:
        qid = row.get('question_id', '')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', qid) or qid in ids:
            raise ValueError('Unsafe/duplicate question ID')
        if set(row) != allowed or row['history'] != []:
            raise ValueError('Only clean initial prompts are accepted')
        ids.add(qid)
    if len(rows) != manifest['retained_questions']:
        raise ValueError('Prompt count does not match subset manifest')
    return rows


class Policy:
    def __init__(self, model_path, settings, max_new_tokens, device):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True,
                                                       **processor_image_kwargs(settings))
        self.processor.tokenizer.padding_side = 'left'
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.bfloat16, device_map=device)
        self.model.eval()
        self.model.config.use_cache = True
        self.loader = make_frame_loader(settings)
        self.max_new_tokens = max_new_tokens

    def __call__(self, row):
        inputs = encode_prompt(self.processor, self.loader, row).to(self.model.device)
        length = inputs['input_ids'].shape[1]
        config = getattr(self.model.config, 'text_config', self.model.config)
        capacity = getattr(config, 'max_position_embeddings', None)
        if capacity and length + self.max_new_tokens > capacity:
            raise ValueError('Conversation exceeds model context; refusing truncation')
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                            use_cache=True, pad_token_id=self.processor.tokenizer.pad_token_id,
                                            eos_token_id=self.processor.tokenizer.eos_token_id)
        return self.processor.batch_decode(generated[:, length:], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)[0]


def model_identity(path):
    path = Path(path).resolve()
    files = list(path.glob('*.safetensors'))
    if not (path / 'config.json').is_file() or not files:
        raise ValueError(f'Expected a local full model/checkpoint: {path}')
    index = path / 'model.safetensors.index.json'
    if index.exists():
        expected = set(json.loads(index.read_text())['weight_map'].values())
        if expected != {p.name for p in files}:
            raise ValueError(f'Incomplete or mixed model shards: {path}')
    return dict(path=str(path), config_sha256=sha256(path / 'config.json'),
                processor_and_config={p.name: sha256(p) for p in sorted(path.iterdir())
                                      if p.is_file() and p.suffix in ('.json', '.jinja')},
                weights={p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(files)})


def tools_identity(config):
    from .tool_backend import thirdparty_root
    repo = Path(config['repo'])
    names = ('qwen_manager.py', 'vlm_response.py', 'annotate/vlm_mask_grounded_org.py', 'eval/build_custom_dataset.py',
             'TubeletGraph/entity_segmentation/cropformer.py', 'TubeletGraph/tubelet/compute_tubelets_sam.py',
             'TubeletGraph/semantic_sim/compute_sim_fcclip.py', 'TubeletGraph/get_prediction.py',
             'TubeletGraph/vlm/prompt_vlm.py', 'TubeletGraph/vlm/state_change_response.py',
             'state_change_cache.py')
    weights = [key for key in config if key.endswith('_checkpoint')]
    vendor = thirdparty_root(config)
    vendor_files = sorted(p for p in vendor.rglob('*') if p.is_file()
                          and p.suffix in ('.py', '.yaml', '.so')
                          and not {'build', '__pycache__', '.git'}.intersection(p.parts))
    return dict(code={name: sha256(repo / name) for name in names},
                vendor_code={str(p.relative_to(vendor)): sha256(p) for p in vendor_files},
                config_sha256=sha256(config['graph_config']), model=model_identity(config['qwen_model']),
                stage2_model=model_identity(config['stage2_model']),
                tool_config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                weights={key: [Path(config[key]).stat().st_size, Path(config[key]).stat().st_mtime_ns]
                         for key in weights})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test-dir', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--tools-config', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--run-config')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--check-report', help='Write the CPU preflight result as JSON')
    p.add_argument('--max-turns', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--limit', type=int)
    p.add_argument('--question-ids', help='JSON list of IDs for a fixed, separately scored pilot')
    p.add_argument('--max-wall-seconds', type=int, default=0, help='Graceful stop budget; 0 disables')
    p.add_argument('--question-timeout-seconds', type=int, default=0,
                   help='Per-question budget, scored as failed on expiry; 0 disables')
    p.add_argument('--policy-device', default='cuda:0')
    p.add_argument('--tool-gpu', required=True, help='Allocated CUDA device token for the separate tool GPU')
    p.add_argument('--allow-shared-gpu', action='store_true', help='Single-question smoke only, on a GPU with >=120 GiB')
    args = p.parse_args()
    if args.max_wall_seconds < 0 or args.question_timeout_seconds < 0:
        p.error('Time budgets must be nonnegative')
    if args.max_wall_seconds and (not args.question_timeout_seconds or
                                  args.max_wall_seconds < args.question_timeout_seconds):
        p.error('Wall budget requires a positive question budget no larger than wall budget')
    if (args.max_turns < 1 or args.max_new_tokens < 1 or args.num_shards < 1
            or not 0 <= args.shard_index < args.num_shards or (args.limit is not None and args.limit < 1)):
        p.error('Invalid limits or shard selection')
    rows = load_test_prompts(args.test_dir)
    if args.question_ids:
        selected = json.loads(Path(args.question_ids).read_text())
        if (not isinstance(selected, list) or any(not isinstance(x, str) for x in selected)
                or not selected or len(selected) != len(set(selected))
                or not set(selected) <= {r['question_id'] for r in rows}):
            p.error('Question IDs must be a nonempty unique list of known IDs')
        rows = [r for r in rows if r['question_id'] in set(selected)]
    rows = rows[args.shard_index::args.num_shards]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        p.error('Empty shard')
    saved = Path(args.run_config) if args.run_config else Path(args.model) / 'gu_sft_config.json'
    if not saved.is_file() and not args.run_config:
        saved = Path(args.model).parent / 'gu_sft_config.json'
    if not saved.is_file():
        p.error('Saved visual settings missing; supply --run-config')
    settings = visual_settings(args.model, {}, saved)
    from .tool_backend import ProcessToolBackend, check_config
    tools_config = json.loads(Path(args.tools_config).read_text())
    check = check_config(tools_config)
    model = model_identity(args.model)
    summary = dict(questions=len(rows), preprocessing=settings, tools=check)
    print(json.dumps(summary, indent=2), flush=True)
    if args.check_report:
        report = Path(args.check_report)
        if report.exists():
            p.error('Check report already exists')
        report.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(report, summary)
    if args.check_only:
        if not check['ready']:
            raise SystemExit(1)
        return
    if not check['ready']:
        raise ValueError('Tool preflight failed; see missing prerequisites above')
    # Formal workers use separate GPUs; a one-question H200 smoke may share one.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if not re.fullmatch(r'cuda:\d+', args.policy_device):
        p.error('Use an explicit --policy-device cuda:N')
    index = int(args.policy_device.split(':')[1])
    policy_gpu = visible[index] if visible != [''] and index < len(visible) else str(index)
    if args.allow_shared_gpu:
        if (len(visible) != 1 or visible == [''] or index != 0 or args.tool_gpu != policy_gpu
                or args.limit != 1 or args.num_shards != 1):
            p.error('Shared GPU mode requires one allocated GPU and --limit 1 --num-shards 1')
        import torch
        properties = torch.cuda.get_device_properties(index)
        if (properties.major, properties.minor) != (9, 0) or properties.total_memory < 120 * 1024**3:
            p.error('Shared smoke requires an SM 9.0 GPU with at least 120 GiB memory')
    elif args.tool_gpu == policy_gpu or (visible != [''] and args.tool_gpu not in visible):
        p.error('Tool GPU must be a different device within CUDA_VISIBLE_DEVICES')
    out = Path(args.output_dir).resolve()
    if out.exists() and not args.resume:
        p.error('Output exists; use --resume for exactly the same run')
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def interrupted(signum, frame):
            raise RunInterrupted(f'Scheduler signal {signum}')
        old = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            run_locked(args, rows, settings, tools_config, model, out)
        finally:
            for s, handler in old.items():
                signal.signal(s, handler)


def run_locked(args, rows, settings, tools_config, model, out):
    from .tool_backend import ProcessToolBackend
    identity = dict(model=model, prompts_sha256=sha256(Path(args.test_dir) / 'test_prompts.jsonl'),
                    gpu_layout='shared_smoke' if args.allow_shared_gpu else 'separate',
                    tools_config=tools_config, tools_identity=tools_identity(tools_config), preprocessing=settings,
                    max_turns=args.max_turns, max_new_tokens=args.max_new_tokens,
                    question_timeout_seconds=args.question_timeout_seconds,
                    question_ids=[r['question_id'] for r in rows],
                    code_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                                 ('rollout.py', 'tool_backend.py', 'tool_worker.py', 'vision.py', 'infer.py', 'data.py')})
    manifest = out / 'run.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError('Resume configuration/model/data/code differs from saved run')
    else:
        if args.resume:
            raise ValueError('Cannot resume without run manifest')
        atomic_json(manifest, identity)
    records = out / 'records'
    records.mkdir(exist_ok=True)
    pending = []
    for row in rows:
        path = records / (row['question_id'] + '.json')
        if not path.exists():
            pending.append(row)
            continue
        value = json.loads(path.read_text())
        if (value.get('question_id') != row['question_id'] or value.get('input') != row['input']
                or value.get('instruction') != row['instruction'] or value.get('context') != 'tool_rollout'
                or value.get('stop_reason') not in ('final_answer', 'generation_error', 'turn_limit',
                                                  'question_timeout', 'tool_response_error', 'sample_error')):
            raise ValueError('Corrupt or mismatched saved record')
    started = time.monotonic()
    policy = Policy(args.model, settings, args.max_new_tokens, args.policy_device) if pending else None
    for row in pending:
        if args.max_wall_seconds and time.monotonic() - started + args.question_timeout_seconds >= args.max_wall_seconds:
            print('Wall budget reached; resume this shard to finish remaining questions.', flush=True)
            break
        qdir = out / 'attempts' / row['question_id'] / uuid.uuid4().hex
        qdir.mkdir(parents=True)
        backend = None
        result = None
        question_started = time.monotonic()
        def expired(signum, frame):
            raise QuestionTimeout()
        old_alarm = signal.signal(signal.SIGALRM, expired)
        signal.alarm(args.question_timeout_seconds)
        try:
            backend = ProcessToolBackend(tools_config, row, qdir, args.tool_gpu)
            with (qdir / 'trace.jsonl').open('x') as log:
                def on_event(event):
                    log.write(json.dumps(event, ensure_ascii=True) + '\n')
                    log.flush()
                    os.fsync(log.fileno())
                def on_response(event):
                    atomic_json(qdir / f"policy-turn-{event['turn']:03d}.json", event)
                result = rollout(row, policy, backend, args.max_turns, on_event, on_response)
        except QuestionTimeout:
            result = {k: row[k] for k in ('question_id', 'input', 'instruction')}
            result.update(stage='answer', context='tool_rollout', response='', valid=False,
                          stop_reason='question_timeout', error='Per-question time budget exceeded')
        except RunInterrupted:
            print('Interrupted; the current unfinished question will be retried on resume.', flush=True)
            break
        except Exception as exc:
            result = {k: row[k] for k in ('question_id', 'input', 'instruction')}
            result.update(stage='answer', context='tool_rollout', response='', valid=False,
                          stop_reason='sample_error', error=f'{type(exc).__name__}: {exc}',
                          failure_kind=getattr(exc, 'failure_kind', 'execution'))
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_alarm)
            if backend is not None:
                try:
                    backend.close()
                except Exception as exc:
                    # A disposable work-tree cleanup failure cannot discard a
                    # completed answer or prevent subsequent questions.
                    if result is not None:
                        result['cleanup_error'] = f'{type(exc).__name__}: {exc}'
                    print(f'Question cleanup failed: {type(exc).__name__}: {exc}', flush=True)
        result['elapsed_seconds'] = time.monotonic() - question_started
        result['attempt_dir'] = str(qdir)
        atomic_json(records / (row['question_id'] + '.json'), result)
        print(json.dumps(dict(question_id=row['question_id'], stop_reason=result['stop_reason'])), flush=True)
        if os.environ.get('RL_EVAL_ROUTE') and os.environ.get('RL_EVAL_CAMPAIGN'):
            try:
                from scripts.rl_eval_queue_race import confirm
                confirm(os.environ['RL_EVAL_CAMPAIGN'], os.environ['RL_EVAL_ROUTE'])
            except Exception as exc:
                # Queue-control errors leave backups intact; they never turn
                # an individual response into a failed evaluation allocation.
                print(f'Queue health confirmation deferred: {type(exc).__name__}: {exc}', flush=True)
    # Reconstruct from atomic per-question records after an interrupted run.
    target = out / 'predictions.jsonl'
    temporary = out / ('predictions.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x') as f:
        for row in rows:
            path = records / (row['question_id'] + '.json')
            if not path.exists():
                continue
            value = json.loads(path.read_text())
            if (value['question_id'] != row['question_id'] or value['input'] != row['input']
                    or value['instruction'] != row['instruction'] or value['context'] != 'tool_rollout'):
                raise ValueError('Corrupt or mismatched saved record')
            f.write(json.dumps(value, ensure_ascii=True) + '\n')
    os.replace(temporary, target)
    completed = sum((records / (row['question_id'] + '.json')).is_file() for row in rows)
    saved_records = [json.loads((records / (r['question_id'] + '.json')).read_text())
                     for r in rows if (records / (r['question_id'] + '.json')).is_file()]
    atomic_json(out / 'progress.json', dict(planned=len(rows), completed=completed,
                                           failed=sum(bool(r.get('error')) for r in saved_records),
                                           response_format_failures=sum(
                                               any(e.get('failure_kind') == 'response_format' for e in r.get('trace', []))
                                               for r in saved_records),
                                           complete=completed == len(rows)))
    print(f'Predictions: {target}', flush=True)


if __name__ == '__main__':
    main()
