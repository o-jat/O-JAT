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

from .latency import timed_call, summarize as summarize_latency
from .data import question_options, parse_action
from .remaining import Remaining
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


FINAL_INSTRUCTION = ('Use only the available evidence and preserve uncertainty. Think inside '
    '<think>...</think>, then output exactly one complete <answer>JSON</answer>. '
    'Do not output a <tool> block or request any tool. A null answer is allowed when uncertain.')
REPAIR_INSTRUCTION = ('The previous generation was incomplete or invalid and has been discarded. '
    'Start again from the valid evidence below. Keep reasoning in <think>...</think>, '
    'then output exactly one complete <tool>JSON</tool> or <answer>JSON</answer>. '
    'Use only the documented keys and exact recognized object names.')


def validate_narrate_objects(arguments, inventory):
    """Bind narrate targets to evidence without requiring verbatim policy copies."""
    if not inventory:
        return dict(objects=[])  # Narrate can inspect the video directly.
    objects = arguments['objects']
    if any(name not in inventory for name in objects):
        objects = inventory  # Never promote invented/paraphrased names to evidence.
    return dict(objects=list(dict.fromkeys(objects)))


def rollout_steps(row, generate, backend=None, max_turns=8, on_event=None, on_response=None,
                  *, deadline=None, on_checkpoint=None):
    if row.get('history') != [] or max_turns < 1:
        raise ValueError('Rollout requires empty initial history and a positive turn limit')
    options = question_options(row)
    if not options:
        raise ValueError('Missing question options')
    started = time.monotonic()
    deadline = started + 3600 if deadline is None else deadline
    prompt = copy.deepcopy(row)
    trace = []
    record = {k: row[k] for k in ('question_id', 'question_type', 'video_id', 'narration_uid',
                                 'input', 'instruction') if k in row}
    record.update(stage='answer', context='tool_rollout', response='', valid=False, trace=trace,
                  deadline_monotonic=deadline, started_monotonic=started,
                  timeout_clock='monotonic_wall', format_repairs=0, final_only_generations=0)
    inventory = None
    timed_out_calls = set()
    mode = 'normal'
    normal_turns = 0

    def save():
        record['elapsed_seconds'] = time.monotonic() - started
        if on_checkpoint:
            on_checkpoint(record)

    def finish(reason, error=None):
        record['stop_reason'] = reason
        if error:
            record['error'] = error
        save()
        return record

    save()
    while True:
        if time.monotonic() >= deadline:
            return finish('question_timeout', 'Whole-question monotonic deadline exhausted')
        if normal_turns >= max_turns or deadline - time.monotonic() <= 120:
            mode = 'final'
        if mode == 'final':
            record['final_only_generations'] += 1
        elif mode == 'repair':
            record['format_repairs'] += 1
        else:
            normal_turns += 1
        current = copy.deepcopy(prompt)
        if mode in ('repair', 'final'):
            current['system'] += '\n\n' + (FINAL_INSTRUCTION if mode == 'final' else REPAIR_INSTRUCTION)
        event = dict(turn=len(trace) + 1, mode=mode, status='generating')
        trace.append(event)
        save()
        generation_started = time.monotonic()
        try:
            generated = generate(current, deadline=deadline, mode=mode)
            if not isinstance(generated, dict) or set(generated) != {'text', 'finish_reason', 'generated_tokens'}:
                raise ValueError('Generation interface requires text, finish_reason, generated_tokens')
            text = generated['text']
            event.update(response=text, finish_reason=generated['finish_reason'],
                         generated_tokens=generated['generated_tokens'], status='generated')
        except (QuestionTimeout, RunInterrupted):
            event.update(status='interrupted', generation_seconds=time.monotonic()-generation_started)
            save()
            raise
        except Exception as exc:
            event.update(status='failure', generation_error=f'{type(exc).__name__}: {exc}',
                         generation_seconds=time.monotonic()-generation_started)
            save()
            return finish('generation_error', event['generation_error'])
        event['generation_seconds'] = time.monotonic() - generation_started
        if on_response:
            on_response(dict(event))
        save()  # Invalid/truncated raw output is diagnostic only, never a history turn.
        if generated['finish_reason'] == 'deadline' or time.monotonic() >= deadline:
            return finish('question_timeout', 'Deadline reached during policy generation')
        try:
            if generated['finish_reason'] == 'length':
                event['length_truncated'] = True
                raise ValueError('Policy generation exhausted max_new_tokens')
            kind, action = parse_action(text, len(options))
            if mode == 'final' and kind != 'answer':
                raise ValueError('Final-only generation returned a forbidden tool call')
            if kind == 'tool' and action['name'] == 'narrate':
                event['narrate_requested_objects'] = action['arguments']['objects']
                action = dict(action, arguments=validate_narrate_objects(action['arguments'], inventory))
                event['narrate_object_binding'] = ('recognized_inventory' if inventory else 'visual_only')
        except (ValueError, TypeError, KeyError) as exc:
            event.update(status='failure', failure_kind='length_truncation' if event.get('length_truncated')
                         else 'response_format', format_error=str(exc))
            if on_event:
                on_event(dict(event))
            save()
            if mode == 'final':
                return finish('final_answer_invalid', str(exc))
            mode = 'repair' if record['format_repairs'] == 0 else 'final'
            continue
        event['action'] = action
        if kind == 'answer':
            event['status'] = 'completed'
            record.update(response=text, prediction=action, valid=True)
            if on_event:
                on_event(dict(event))
            return finish('final_answer')
        # No tool may consume the final-answer reserve, even after a long generation.
        if deadline - time.monotonic() <= 120:
            event.update(status='skipped', failure_kind='answer_reserve', executed=False)
            save()
            mode = 'final'
            continue
        call_key = json.dumps(action, sort_keys=True)
        if call_key in timed_out_calls:
            event.update(status='skipped', failure_kind='tool_timeout', executed=False)
            save()
            mode = 'final'
            continue
        tool_started = time.monotonic()
        event.update(status='tool_running', tool_deadline_monotonic=deadline - 120,
                     tool_timeout_seconds=min(1800 if action["name"] == "track" else 600, deadline-tool_started-120))
        save()
        try:
            observation = yield (action['name'], action['arguments'])
            if observation is None:
                raise ValueError('Tool returned no observation')
            observation_text(observation)
            if isinstance(observation, dict) and observation.get('status') == 'failure':
                event.update(status='failure', failure_kind=observation.get('failure_kind', 'execution'))
            else:
                event['status'] = 'completed'
            if action['name'] == 'segment':
                candidates = observation if isinstance(observation, list) else observation.get('recognized_objects')
                if isinstance(candidates, list) and all(isinstance(x, str) for x in candidates):
                    inventory = candidates
        except (QuestionTimeout, RunInterrupted):
            event.update(status='interrupted', tool_seconds=time.monotonic()-tool_started)
            save()
            raise
        except Exception as exc:
            kind = getattr(exc, 'failure_kind', 'execution')
            event.update(status='failure', failure_kind=kind, tool_error=f'{type(exc).__name__}: {exc}')
            observation = dict(status='failure', failure_kind=kind, error=event['tool_error'])
            if kind == 'tool_timeout':
                timed_out_calls.add(call_key)
            if kind == 'answer_reserve':
                mode = 'final'
        event['tool_seconds'] = time.monotonic() - tool_started
        event['observation'] = observation_text(observation)
        # Only a syntactically valid action plus an actual observation enters history.
        prompt['history'].append([text, event['observation']])
        if on_event:
            on_event(dict(event))
        save()
        mode = 'final' if event.get('failure_kind') in ('tool_timeout', 'answer_reserve') else 'normal'


def rollout(row, generate, backend, max_turns=8, on_event=None, on_response=None,
            *, deadline=None, on_checkpoint=None):
    deadline = time.monotonic() + 3600 if deadline is None else deadline
    steps = rollout_steps(row, generate, backend, max_turns, on_event, on_response,
                          deadline=deadline, on_checkpoint=on_checkpoint)
    try:
        request = next(steps)
        while True:
            try:
                observation = backend.call(*request, deadline=deadline)
            except (QuestionTimeout, RunInterrupted) as exc:
                steps.throw(exc)  # Commit interrupted tool timing before propagating.
                raise
            except Exception as exc:
                request = steps.throw(exc)
            else:
                request = steps.send(observation)
    except StopIteration as done:
        return done.value
    finally:
        steps.close()


def load_test_prompts(test_dir):
    root = Path(test_dir)
    manifest = json.loads((root / 'preparation.json').read_text())
    if manifest.get('status') != 'complete' or manifest.get('subset') not in ('single_answer_only','all_answers'):
        raise ValueError('Use a completed evaluation bundle with an explicit answer-selection policy')
    if sha256(root / 'test_prompts.jsonl') != manifest['output_sha256']['test_prompts.jsonl']:
        raise ValueError('Prompt checksum mismatch')
    # Decode each sample's media inside its error boundary. A missing/corrupt
    # video must become a failed sample, not prevent every shard from starting.
    rows = read_prompts(root / 'test_prompts.jsonl', stage='all', check_media=False)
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

    def __call__(self, row, *, deadline=None, mode='normal'):
        from transformers import StoppingCriteria, StoppingCriteriaList
        if deadline is not None and time.monotonic() >= deadline:
            raise QuestionTimeout('Policy deadline already exhausted')
        inputs = encode_prompt(self.processor, self.loader, row).to(self.model.device)
        length = inputs['input_ids'].shape[1]
        config = getattr(self.model.config, 'text_config', self.model.config)
        capacity = getattr(config, 'max_position_embeddings', None)
        if capacity and length + self.max_new_tokens > capacity:
            raise ValueError('Conversation exceeds model context; refusing truncation')
        class DeadlineStop(StoppingCriteria):
            expired = False
            def __call__(self, input_ids, scores, **kwargs):
                self.expired = deadline is not None and time.monotonic() >= deadline
                return self.expired
        stopping = DeadlineStop()
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                use_cache=True, pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                stopping_criteria=StoppingCriteriaList([stopping]))
        tokens = generated[:, length:]
        count = int(tokens.shape[1])
        eos = self.processor.tokenizer.eos_token_id
        eos = eos if isinstance(eos, (list, tuple)) else [eos]
        ended = count > 0 and int(tokens[0, -1]) in eos
        reason = 'deadline' if stopping.expired else 'length' if count >= self.max_new_tokens and not ended else 'stop'
        return dict(text=self.processor.batch_decode(tokens, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False)[0], finish_reason=reason, generated_tokens=count)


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
                track_model=model_identity(config['track_model']),
                tool_config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                weights={key: [Path(config[key]).stat().st_size, Path(config[key]).stat().st_mtime_ns]
                         for key in weights})


def validate_shared_headroom(major, minor, total_bytes, free_bytes):
    # Covers an additional 8B policy, the 32B tool model, activations and a reserve.
    gib = 1024**3
    if (major, minor) != (9, 0) or total_bytes < 120*gib or free_bytes < 100*gib:
        raise ValueError('Attached H200 execution requires >=120 GiB total and >=100 GiB free before loading')


def require_single_answer_dataset(directory):
    directory = Path(directory)
    metadata = json.loads((directory / 'preparation.json').read_text())
    if metadata.get('subset') != 'single_answer_only':
        raise ValueError('Evaluation is restricted to the single-answer-only dataset')
    from .evaluate_test import load_subset
    gold, _ = load_subset(directory)
    if any(len(row['answer_idx']) != 1 for row in gold):
        raise ValueError('Multi-answer question found in evaluation dataset')
    return {row['question_id'] for row in gold}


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
    p.add_argument('--preflight-report', help='Passed GPU startup report matching this source/config')
    p.add_argument('--skip-preflight', action='store_true',
                   help='Run evaluation directly without tool dependency/import probes')
    p.add_argument('--virtual-shard-size', type=int, default=10)
    p.add_argument('--max-turns', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=4096)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--limit', type=int)
    p.add_argument('--question-ids', help='JSON list of IDs for a fixed, separately scored pilot')
    p.add_argument('--max-wall-seconds', type=int, default=0, help='Graceful stop budget; 0 disables')
    p.add_argument('--question-timeout-seconds', type=int, default=3600,
                   help='Per-question budget, scored as failed on expiry; 0 disables')
    p.add_argument('--policy-device', default='cuda:0')
    p.add_argument('--tool-gpu', required=True, help='Allocated CUDA device token for the separate tool GPU')
    p.add_argument('--shared-allocation', action='store_true',
                   help='Run within an existing Slurm job on one H200 with checked memory headroom')
    p.add_argument('--allow-shared-gpu', action='store_true', help='Single-question smoke only, on a GPU with >=120 GiB')
    args = p.parse_args()
    if args.skip_preflight:
        p.error('--skip-preflight is forbidden for the repaired pipeline')
    if args.max_new_tokens != 4096 or args.question_timeout_seconds != 3600:
        p.error('Repaired evaluation requires 4096 output tokens and a 3600-second question deadline')
    if args.virtual_shard_size < 1:
        p.error('Virtual shard size must be positive')
    if args.skip_preflight and (args.check_only or args.check_report):
        p.error('--skip-preflight cannot be combined with a preflight report/check')
    if args.max_wall_seconds < 0 or args.question_timeout_seconds < 0:
        p.error('Time budgets must be nonnegative')
    if args.max_wall_seconds and (not args.question_timeout_seconds or
                                  args.max_wall_seconds < args.question_timeout_seconds):
        p.error('Wall budget requires a positive question budget no larger than wall budget')
    if (args.max_turns < 1 or args.max_new_tokens < 1 or args.num_shards < 1
            or not 0 <= args.shard_index < args.num_shards or (args.limit is not None and args.limit < 1)):
        p.error('Invalid limits or shard selection')
    require_single_answer_dataset(args.test_dir)
    rows = load_test_prompts(args.test_dir)
    if args.question_ids:
        selected = json.loads(Path(args.question_ids).read_text())
        if (not isinstance(selected, list) or any(not isinstance(x, str) for x in selected)
                or not selected or len(selected) != len(set(selected))
                or not set(selected) <= {r['question_id'] for r in rows}):
            p.error('Question IDs must be a nonempty unique list of known IDs')
        by_id = {r['question_id']: r for r in rows}
        rows = [by_id[qid] for qid in selected]
    rows = rows[args.shard_index::args.num_shards]
    if os.environ.get('HANDY_REMAINING_SPEC'):
        rows = list(reversed(rows))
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
    from .preflight import verify
    if not args.check_only:
        verify(args.preflight_report, tools_config)
    check = check_config(tools_config) if args.check_only else {'ready': True, 'gpu_report': args.preflight_report}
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
    if check is not None and not check['ready']:
        raise ValueError('Tool preflight failed; see missing prerequisites above')
    # Formal workers use separate GPUs; a one-question H200 smoke may share one.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if not re.fullmatch(r'cuda:\d+', args.policy_device):
        p.error('Use an explicit --policy-device cuda:N')
    index = int(args.policy_device.split(':')[1])
    policy_gpu = visible[index] if visible != [''] and index < len(visible) else str(index)
    if args.shared_allocation:
        if (len(visible) != 1 or visible == [''] or index != 0 or args.tool_gpu != policy_gpu
                or not os.environ.get('SLURM_JOB_ID')
                or os.environ.get('HANDY_ATTACH_JOB_ID') != os.environ.get('SLURM_JOB_ID')):
            p.error('Attached execution must use one GPU within the explicitly selected Slurm allocation')
        import torch
        properties = torch.cuda.get_device_properties(index)
        free_bytes, _ = torch.cuda.mem_get_info(index)
        validate_shared_headroom(properties.major, properties.minor, properties.total_memory, free_bytes)
    elif args.allow_shared_gpu:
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
                    gpu_layout=('shared_existing_allocation' if args.shared_allocation else
                                'shared_smoke' if args.allow_shared_gpu else 'separate'),
                    allocation_job_id=os.environ.get('SLURM_JOB_ID') if args.shared_allocation else None,
                    tools_config=tools_config, tools_identity=tools_identity(tools_config), preprocessing=settings,
                    max_turns=args.max_turns, max_new_tokens=args.max_new_tokens,
                    question_timeout_seconds=args.question_timeout_seconds,
                    question_ids=[r['question_id'] for r in rows], virtual_shard_size=args.virtual_shard_size,
                    scheduler='sequential_deadline_v1', tool_stage_policy='bounded_recovery', question_timeout_clock='monotonic_wall',
                    code_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                                 ('rollout.py', 'tool_backend.py', 'tool_worker.py', 'partial_state.py', 'vision.py', 'infer.py', 'data.py', 'latency.py', 'stage_scheduler.py', 'stage_worker.py', 'remaining.py', 'virtual_shards.py', 'eval_mask.py', 'eval_mask_filtering.py', 'preflight.py')})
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
    remaining = None  # A repaired evaluation never reuses pre-fix predictions.
    pending = []
    for row in rows:
        path = records / (row['question_id'] + '.json')
        if not path.exists() and remaining is not None:
            external = remaining.external(row)
            if external is not None:
                atomic_json(path, external)
        if not path.exists():
            pending.append(row)
            continue
        value = json.loads(path.read_text())
        if (value.get('question_id') != row['question_id'] or value.get('input') != row['input']
                or value.get('instruction') != row['instruction'] or value.get('context') != 'tool_rollout'
                or value.get('stop_reason') not in ('final_answer', 'generation_error', 'turn_limit',
                                                  'question_timeout', 'tool_response_error', 'sample_error', 'final_answer_invalid')):
            raise ValueError('Corrupt or mismatched saved record')
    started = time.monotonic()
    from .virtual_shards import run_virtual_shards
    interruption = None
    try:
        run_virtual_shards(args, rows, lambda: Policy(args.model, settings, args.max_new_tokens, args.policy_device),
                           tools_config, out, records, remaining)
    except RunInterrupted as exc:
        interruption = exc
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
                                           invalid_stage_calls=sum(r.get('invalid_stage_calls', 0) for r in saved_records),
                                           invalid_stage_samples=sum(bool(r.get('invalid_stage_calls')) for r in saved_records),
                                           complete=completed == len(rows)))
    print(f'Predictions: {target}', flush=True)
    if interruption is not None:
        raise interruption


if __name__ == '__main__':
    main()
