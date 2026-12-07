#!/usr/bin/env python3
"""Bounded, paired RL experiment with saved completions and fixed-prompt checks."""
import ast
from collections import Counter, defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gu_sft.data import parse_action, tagged_json, question_options, read_data, validate_answer
from gu_sft.rl_data import answer_metadata, answer_reward, format_reward, history_evidence, tool_reward


def legacy_tool_reward(source):
    """Execute only the archived reward function, leaving its source untouched."""
    from gu_sft.rl_data import valid_tool_call
    tree = ast.parse(Path(source).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('tool_reward', 'answer_reward')]
    namespace = dict(format_reward=format_reward, tagged_json=tagged_json,
                     valid_tool_call=valid_tool_call, validate_answer=validate_answer)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    archived_reward = namespace['tool_reward']
    archived_answer = namespace['answer_reward']

    def reward(text, evidence, expected_tool, alpha1=0.4, alpha2=0.3,
               wrong_stage_reward=0.2):
        # Preserve the archived objective when the current entry point passes
        # its new partial-credit setting to this diagnostic control function.
        return archived_reward(text, evidence, expected_tool, alpha1, alpha2)

    def answer(text, gold_answer, option_count, partial_reward=0.2):
        return archived_answer(text, gold_answer, option_count)

    reward.answer_reward = answer
    return reward


def metadata(row):
    stage = row.get('_stage') or ('segment', 'narrate', 'track', 'answer')[len(row['history'])]
    gold, count = answer_metadata(row) if stage == 'answer' else (None, None)
    return dict(question_id=row['question_id'], stage=stage, gold_answer=gold,
                option_count=count, tool_evidence=history_evidence(row['history']))


def response_metrics(text, info, old_tool_reward):
    stage = info['stage']
    kind = 'answer' if stage == 'answer' else 'tool'
    parser_valid, stage_match = False, False
    error = None
    try:
        actual_kind, payload = parse_action(text, info['option_count'])
        parser_valid = True
        stage_match = actual_kind == kind and (kind == 'answer' or payload['name'] == stage)
    except (ValueError, TypeError) as exc:
        error = str(exc)
    if kind == 'answer':
        score = answer_reward(text, info['gold_answer'], info['option_count'])
        old_score = old_tool_reward.answer_reward(text, info['gold_answer'], info['option_count'])
        try:
            option = tagged_json(text, 'answer').get('answer')
            option_correct = type(option) is int and option == info['gold_answer']
        except (ValueError, TypeError):
            option_correct = False
    else:
        score = tool_reward(text, info['tool_evidence'], stage)
        old_score = old_tool_reward(text, info['tool_evidence'], stage)
        option_correct = None
    return dict(**info, envelope_valid=bool(format_reward(text, kind)),
                parser_valid=parser_valid, stage_match=stage_match, parser_error=error,
                strict_reward=score, legacy_reward=old_score, option_correct=option_correct,
                valid_correct_answer=bool(parser_valid and stage_match and option_correct) if kind == 'answer' else None)


def summarize(records):
    result = {}
    for stage in ('all', 'segment', 'narrate', 'track', 'answer'):
        rows = [r for r in records if stage == 'all' or r['stage'] == stage]
        if not rows:
            continue
        summary = dict(responses=len(rows))
        for key in ('envelope_valid', 'parser_valid', 'stage_match', 'strict_reward', 'legacy_reward'):
            summary[key] = sum(r[key] for r in rows) / len(rows)
        answers = [r for r in rows if r['stage'] == 'answer']
        if answers:
            summary['answer_option_accuracy'] = sum(r['option_correct'] for r in answers)/len(answers)
            summary['valid_answer_accuracy'] = sum(r['valid_correct_answer'] for r in answers)/len(answers)
            summary['answer_count'] = len(answers)
        if all('advantage' in r for r in rows):
            groups = defaultdict(list)
            for row in rows:
                groups[(row['policy_step'], row['microstep'], row['question_id'], row['stage'])].append(row)
            if any(len(group) != 8 for group in groups.values()):
                raise ValueError('Expected eight completions per recorded training group')
            summary['prompt_groups'] = len(groups)
            summary['zero_variance_group_fraction'] = sum(
                all(abs(r['advantage']) < 1e-8 for r in group) for group in groups.values())/len(groups)
        result[stage] = summary
    return result


def write_record(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False)+'\n')


def run():
    import numpy as np
    import torch
    from transformers import TrainerCallback
    from trl.models.utils import unwrap_model_for_generation
    from gu_sft.infer import encode_prompt
    from gu_sft.vision import make_frame_loader
    from training import rl

    root = Path(os.environ['GU_RL_QUALITY_DIR'])
    arm = os.environ['GU_RL_QUALITY_ARM']
    if arm not in ('control', 'candidate'):
        raise ValueError('Unknown experiment arm')
    root.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get('RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    old_reward = legacy_tool_reward(os.environ['GU_RL_LEGACY_REWARD'])
    if arm == 'control':
        rl.tool_reward = old_reward
        rl.answer_reward = old_reward.answer_reward
    evaluation_rows = read_data(os.environ['GU_RL_QUALITY_EVAL_DATA'])
    if len(evaluation_rows) % world:
        raise ValueError('Fixed evaluation must divide evenly across ranks')
    eval_steps = {0, 10, 20, 32}

    class QualityCallback(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer
            self.seen = set()

        def evaluate(self, step):
            if step in self.seen:
                return
            self.seen.add(step)
            trainer = self.trainer
            trainer.accelerator.wait_for_everyone()
            training = trainer.model.training
            python_state, numpy_state = random.getstate(), np.random.get_state()
            settings = json.loads((Path(trainer.args.output_dir)/'gu_sft_config.json').read_text())
            loader = make_frame_loader(settings)
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    with unwrap_model_for_generation(trainer.model_wrapped, trainer.accelerator) as model:
                        model.eval()
                        config = deepcopy(trainer.generation_config)
                        config.do_sample = False
                        config.num_return_sequences = 1
                        config.return_dict_in_generate = False
                        config.max_new_tokens = 1024
                        config.use_cache = True
                        for row in evaluation_rows[rank::world]:
                            encoded = encode_prompt(trainer.processing_class, loader, row).to(trainer.accelerator.device)
                            with torch.inference_mode():
                                output = model.generate(**encoded, generation_config=config, synced_gpus=False)
                            text = trainer.processing_class.decode(output[0, encoded['input_ids'].shape[1]:], skip_special_tokens=True)
                            record = response_metrics(text, metadata(row), old_reward)
                            write_record(root/f'fixed-rank{rank}.jsonl', dict(arm=arm, step=step, response=text, **record))
                            del encoded, output
                        model.train(training)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
            trainer.accelerator.wait_for_everyone()
            if rank == 0:
                records = [json.loads(line) for i in range(world)
                           for line in (root/f'fixed-rank{i}.jsonl').read_text().splitlines()]
                records = [r for r in records if r['step'] == step]
                if len(records) != len(evaluation_rows):
                    raise ValueError('Incomplete fixed evaluation')
                report = dict(arm=arm, step=step, metrics=summarize(records),
                              scope='Fixed recorded histories from SFT training data; diagnostic, not held-out accuracy.')
                (root/f'fixed-step-{step}.json').write_text(json.dumps(report, indent=2)+'\n')
                print('RL_FIXED_EVALUATION '+json.dumps(report), flush=True)
            trainer.accelerator.wait_for_everyone()

        def on_train_begin(self, args, state, control, **kwargs):
            self.evaluate(0)

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in eval_steps:
                self.evaluate(state.global_step)
            if state.global_step == 32:
                control.should_save = True
            return control

    class QualityTrainer(rl.GRPOTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(QualityCallback(self))

        def _generate_and_score_completions(self, inputs):
            result = super()._generate_and_score_completions(inputs)
            texts = self.processing_class.batch_decode(result['completion_ids'], skip_special_tokens=True)
            for index, (row, text) in enumerate(zip(inputs, texts)):
                stage = 'answer' if row['turn_type'] == 'answer' else row['expected_tool']
                info = dict(question_id=row['question_id'], stage=stage,
                            gold_answer=row['gold_answer'], option_count=row['option_count'],
                            tool_evidence=row['tool_evidence'])
                record = response_metrics(text, info, old_reward)
                write_record(root/f'training-rank{rank}.jsonl', dict(
                    arm=arm, policy_step=self.state.global_step, microstep=self._step,
                    completion_index=index, response=text, advantage=result['advantages'][index].item(), **record))
            return result

    rl.GRPOTrainer = QualityTrainer
    rl.main()
    torch.distributed.barrier()
    if rank == 0:
        records = [json.loads(line) for i in range(world)
                   for line in (root/f'training-rank{i}.jsonl').read_text().splitlines()]
        (root/'training-summary.json').write_text(json.dumps(summarize(records), indent=2)+'\n')
        (root/'complete.json').write_text(json.dumps(dict(arm=arm, updates=32, training_responses=len(records)))+'\n')
    torch.distributed.barrier()


if __name__ == '__main__':
    run()
