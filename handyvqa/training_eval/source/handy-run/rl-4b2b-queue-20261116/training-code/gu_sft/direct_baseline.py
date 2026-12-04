"""Single-pass visual Qwen baseline on the exact selected HanDyVQA questions."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import time

from .data import question_options
from .evaluate_test import load_subset, score
from .infer import encode_prompt, parse_prediction, visual_settings
from .rollout import Policy, atomic_json, load_test_prompts, model_identity, sha256
from .vision import make_frame_loader, processor_image_kwargs
from .task_prompt import format_instruction, TASK_INSTRUCTION
from TubeletGraph.vlm_response import loads


SYSTEM = (
    'Answer the multiple-choice question using only visible evidence in the video frames, '
    'which are provided in chronological order. Do not infer unseen events. '
    'Choose the best-supported option, or use null if there is insufficient evidence. '
    'Answer indices are zero-based. Return only '
    '<answer>{"report":"brief visual evidence", "answer":0, "confidence":0.0}</answer>. '
    'The report must be a string, answer an integer option index or null, and confidence a number from 0 to 1.'
)


def direct_prompt(row):
    """Drop the tool-policy system and all histories; never read target labels."""
    if row.get('history') != []:
        raise ValueError('Direct baseline requires empty initial history')
    question = json.loads(row['instruction'].rsplit('\n\n', 1)[1])
    if set(question) != {'question', 'options'} or question['options'] != question_options(row):
        raise ValueError('Question/options differ from the selected evaluation prompt')
    return dict(system=SYSTEM, instruction=format_instruction(question),
                input=row['input'], history=[], _stage='answer', _source=row['_source'])


def parse_answer(raw, row):
    # Keep accepted answers compatible with the existing video_only scorer.
    value = parse_prediction(raw, dict(row, _stage='answer'))
    # Also reject duplicate keys/nonfinite JSON rather than accepting the last key.
    loads(raw.split('<answer>', 1)[1].split('</answer>', 1)[0])
    return value


def identity(args, rows, settings):
    repo = Path(__file__).resolve().parents[1]
    files = ('gu_sft/direct_baseline.py', 'gu_sft/vision.py', 'gu_sft/infer.py',
             'gu_sft/rollout.py', 'gu_sft/data.py', 'gu_sft/evaluate_test.py',
             'gu_sft/task_prompt.py', 'TubeletGraph/vlm_response.py')
    return dict(method='mllm_direct_prompting', context='video_only',
                model=model_identity(args.model), test_dir=str(Path(args.test_dir).resolve()),
                prompts_sha256=sha256(Path(args.test_dir)/'test_prompts.jsonl'),
                preparation_sha256=sha256(Path(args.test_dir)/'preparation.json'),
                question_ids=[row['question_id'] for row in rows], system_prompt=SYSTEM,
                task_instruction=TASK_INSTRUCTION,
                visual_settings=settings, max_new_tokens=args.max_new_tokens,
                do_sample=False, precision='bf16', calls_per_question=1, tools_used=False,
                code_sha256={name:sha256(repo/name) for name in files})


def inspect_inputs(processor, loader, row, max_new_tokens, capacity):
    inputs = encode_prompt(processor, loader, direct_prompt(row))
    count = inputs['input_ids'].shape[1]
    if count + max_new_tokens > capacity:
        raise ValueError('Visual prompt exceeds model context; refusing truncation')
    if 'pixel_values' not in inputs or 'image_grid_thw' not in inputs or not len(inputs['image_grid_thw']):
        raise ValueError('Direct baseline received no visual inputs')
    metadata = dict(input_tokens=count, frame_count=len(inputs['image_grid_thw']),
                    pixel_values_shape=list(inputs['pixel_values'].shape), has_pixel_values=True)
    return inputs, metadata


class DirectModel(Policy):
    def __call__(self, row):
        config = getattr(self.model.config, 'text_config', self.model.config)
        inputs, metadata = inspect_inputs(self.processor, self.loader, row, self.max_new_tokens,
                                         config.max_position_embeddings)
        inputs = inputs.to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                use_cache=True, pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id)
        suffix = generated[:, inputs['input_ids'].shape[1]:]
        raw = self.processor.batch_decode(suffix, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)[0]
        metadata.update(generated_tokens=suffix.shape[1], token_limit_reached=suffix.shape[1]>=self.max_new_tokens)
        return raw, metadata


def execute(rows, generate, output, *, max_wall_seconds=0):
    """Commit raw answers first, resume completed work, and stop on infrastructure errors."""
    output = Path(output)
    records = output/'records'
    records.mkdir(exist_ok=True)
    started = time.monotonic()
    completed = []
    for row in rows:
        if max_wall_seconds and time.monotonic()-started >= max_wall_seconds:
            atomic_json(output/'progress.json', dict(complete=False, completed=len(completed), total=len(rows),
                                                    stop_reason='wall_budget'))
            return False
        path = records/(row['question_id']+'.json')
        record = json.loads(path.read_text()) if path.exists() else None
        if record is not None:
            if any(record.get(k) != row[k] for k in ('question_id','input','instruction')):
                raise ValueError('Saved baseline record differs from selected question')
            if record.get('context') != 'video_only' or record.get('simulation_only'):
                raise ValueError('Saved record is not a real direct baseline prediction')
        if record is None or record.get('status') == 'generation_error':
            record = {k:row[k] for k in ('question_id','question_type','video_id','narration_uid','input','instruction')}
            record.update(stage='answer', context='video_only', method='mllm_direct_prompting', status='generating')
            begin = time.monotonic()
            try:
                raw, metadata = generate(row)
            except Exception as exc:
                record.update(status='generation_error', error=f'{type(exc).__name__}: {exc}',
                              elapsed_seconds=time.monotonic()-begin)
                atomic_json(path, record)
                raise
            record.update(response=raw, generation=metadata, elapsed_seconds=time.monotonic()-begin, status='received')
            atomic_json(path, record)  # Exact raw response survives parsing errors or interruption.
        if record.get('status') not in ('received', 'complete'):
            raise ValueError('Unknown baseline record state')
        # Reparse on resume; never trust a saved validity flag.
        record.pop('error', None)
        record.pop('prediction', None)
        try:
            record.update(prediction=parse_answer(record['response'], row), valid=True)
        except (ValueError, TypeError, AttributeError) as exc:
            record.update(valid=False, error=f'{type(exc).__name__}: {exc}')
        record['status'] = 'complete'
        atomic_json(path, record)
        if not completed and not record['valid']:
            atomic_json(output/'progress.json', dict(complete=False, completed=1, total=len(rows),
                                                    stop_reason='first_question_format_failure'))
            raise ValueError('First-question baseline check failed; inspect the preserved raw response')
        completed.append(record)
        mean = sum(r['elapsed_seconds'] for r in completed)/len(completed)
        progress = dict(complete=len(completed)==len(rows), completed=len(completed), total=len(rows),
                        valid=sum(r['valid'] for r in completed), mean_generation_seconds=mean,
                        estimated_remaining_generation_seconds=mean*(len(rows)-len(completed)))
        atomic_json(output/'progress.json', progress)
        print(json.dumps(progress), flush=True)
    temporary = output/'predictions.jsonl.tmp'
    with temporary.open('w') as stream:
        for record in completed:
            stream.write(json.dumps(record, ensure_ascii=False)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output/'predictions.jsonl')
    return True


def check_gpu(weight_bytes):
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError('The direct baseline requires exactly one allocated GPU')
    props = torch.cuda.get_device_properties(0)
    if props.major < 8 or props.total_memory < weight_bytes + 12 * 1024**3:
        raise ValueError('BF16 32B baseline requires an Ampere-or-newer GPU with weights plus 12 GiB headroom')
    return dict(name=props.name, memory_bytes=props.total_memory, capability=[props.major,props.minor],
                weight_bytes=weight_bytes, torch=torch.__version__, slurm_job_id=os.environ.get('SLURM_JOB_ID'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('test-dir','model','vision-config','output-dir'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--max-wall-seconds', type=int, default=13800)
    args = p.parse_args()
    if args.max_new_tokens < 1 or args.max_wall_seconds < 0:
        p.error('Invalid generation or wall-time budget')
    rows = load_test_prompts(args.test_dir)
    settings = visual_settings(args.model, {}, args.vision_config)
    expected = identity(args, rows, settings)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'baseline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.preflight_only:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, **processor_image_kwargs(settings))
            loader = make_frame_loader(settings)
            capacity = json.loads((Path(args.model)/'config.json').read_text())['text_config']['max_position_embeddings']
            measurements = []
            for row in rows:
                _, metadata = inspect_inputs(processor, loader, row, args.max_new_tokens, capacity)
                measurements.append(dict(question_id=row['question_id'], **metadata))
                if len(measurements) % 20 == 0:
                    print(f'CPU visual preflight {len(measurements)}/{len(rows)}', flush=True)
            atomic_json(output/'preflight.json', dict(passed=True, gpu_inference_verified=False,
                        identity=expected, measurements=measurements,
                        max_input_tokens=max(m['input_tokens'] for m in measurements)))
            return
        preflight = json.loads((output/'preflight.json').read_text())
        if preflight.get('passed') is not True or preflight.get('identity') != expected:
            raise ValueError('Missing or stale visual preflight; rerun --preflight-only')
        manifest = output/'run.json'
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text()) != expected:
                raise ValueError('Resume requires unchanged model, samples, prompts and code')
        else:
            atomic_json(manifest, expected)
        weights = json.loads((Path(args.model)/'model.safetensors.index.json').read_text())['metadata']['total_size']
        atomic_json(output/'hardware.json', check_gpu(weights))
        # Signals terminate without deleting any responses already committed.
        def interrupted(signum, frame):
            raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        if (output/'metrics.json').exists():
            print('Baseline already complete; no repeated inference.', flush=True)
            return
        model = DirectModel(args.model, settings, args.max_new_tokens, 'cuda:0')
        if not execute(rows, model, output, max_wall_seconds=args.max_wall_seconds):
            raise SystemExit(75)
        gold, prompts = load_subset(args.test_dir)
        predictions = [json.loads(line) for line in (output/'predictions.jsonl').read_text().splitlines()]
        metrics = score(gold, prompts, predictions, context='video_only')
        metrics.update(method='mllm_direct_prompting', model=expected['model'],
                       predictions_sha256=sha256(output/'predictions.jsonl'),
                       prompts_sha256=expected['prompts_sha256'],
                       generation_gpu_hours=sum(r['elapsed_seconds'] for r in predictions)/3600,
                       cost_excludes_model_load_queue_and_interrupted_attempts=True)
        atomic_json(output/'metrics.json', metrics)
        print(json.dumps(metrics['metrics'], indent=2), flush=True)


if __name__ == '__main__':
    main()
