"""Durable, CPU-readable rollout records and reward diagnostics for HandVQA."""
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

from TubeletGraph.vlm_response import loads as strict_json
from .data import parse_action, validate_answer
from .rl_data import answer_reward, format_reward, tool_reward, valid_tool_call


def reward_components(text, row, parameters):
    if parameters.get('reward_design') == 'paper_judge':
        from .rl_paper_rewards import paper_reward_components
        return paper_reward_components(text,row,parameters)
    kind = row['turn_type']
    stage = 'answer' if kind == 'answer' else row['expected_tool']
    result = dict(stage=stage, envelope_valid=bool(format_reward(text, kind)),
                  json_valid=False, schema_valid=False, parser_valid=False,
                  stage_correct=False, arguments_valid=None, prerequisites_present=None,
                  option_correct=None, report_nonempty=None, valid_answer_correct=None,
                  parser_error=None)
    payload = None
    if isinstance(text,str) and text.count(f'<{kind}>') == text.count(f'</{kind}>') == 1:
        try:
            payload = strict_json(text.split(f'<{kind}>', 1)[1].split(f'</{kind}>', 1)[0])
            result['json_valid'] = True
        except (ValueError, TypeError):
            pass
    try:
        parsed_kind, parsed = parse_action(text, row.get('option_count'))
        result['parser_valid'] = True
        result['stage_correct'] = parsed_kind == kind and (
            kind == 'answer' or parsed['name'] == stage)
    except (ValueError, TypeError) as exc:
        result['parser_error'] = str(exc)
    if kind == 'tool':
        valid = (isinstance(payload, dict) and set(payload) == {'name', 'arguments'}
                 and valid_tool_call(payload))
        result['schema_valid'] = result['arguments_valid'] = bool(valid)
        required = {'segment': set(), 'narrate': {'segment'}, 'track': {'segment', 'narrate'}}[stage]
        result['prerequisites_present'] = required.issubset(set(row.get('tool_evidence') or []))
        result['computed_reward'] = tool_reward(
            text, row.get('tool_evidence') or [], stage,
            parameters.get('alpha1', .4), parameters.get('alpha2', .3),
            wrong_stage_reward=parameters.get('tool_wrong_stage_reward', .2))
    else:
        try:
            validate_answer(payload, row['option_count'])
            result['schema_valid'] = True
        except (ValueError, TypeError):
            pass
        result['option_correct'] = bool(isinstance(payload, dict)
            and type(payload.get('answer')) is int and payload['answer'] == row['gold_answer'])
        result['report_nonempty'] = bool(isinstance(payload, dict)
            and isinstance(payload.get('report'), str) and payload['report'].strip())
        result['valid_answer_correct'] = bool(result['parser_valid'] and result['stage_correct']
            and result['option_correct'] and result['report_nonempty'])
        result['computed_reward'] = answer_reward(text, row['gold_answer'], row['option_count'],
            partial_reward=parameters.get('answer_partial_reward', .2))
    return result


def summarize_completions(records, num_generations):
    summaries = {}
    for stage in ('all', 'segment', 'narrate', 'track', 'answer'):
        rows = [r for r in records if stage == 'all' or r['stage'] == stage]
        if not rows:
            continue
        summary = dict(completion_count=len(rows), reward=sum(r['reward'] for r in rows)/len(rows))
        for key in ('envelope_valid', 'json_valid', 'schema_valid', 'parser_valid',
                    'stage_correct', 'arguments_valid', 'prerequisites_present',
                    'option_correct', 'report_nonempty', 'valid_answer_correct',
                    'r_format','r_tool_call','r_tool_order','r_correctness',
                    'judge_available','optimization_skipped'):
            values = [r[key] for r in rows if r.get(key) is not None]
            if values:
                summary[key] = sum(values)/len(values)
        groups = defaultdict(list)
        for row in rows:
            groups[row['group_id']].append(row)
        if any(len(g) != num_generations for g in groups.values()):
            raise ValueError('Incomplete distributed completion group in reward diagnostics')
        summary['group_count'] = len(groups)
        summary['zero_reward_variance'] = sum(
            max(r['reward'] for r in group)-min(r['reward'] for r in group) < 1e-8
            for group in groups.values())/len(groups)
        summaries[stage] = summary
    return summaries


def _safe_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _safe_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe_json(v) for v in value]
    return value


class CompletionJournal:
    def __init__(self, directory, rank, world_size, session, num_generations, parameters):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rank, self.world_size, self.session = rank, world_size, session
        self.num_generations, self.parameters = num_generations, dict(parameters)
        self.seen_prompts = set()

    def append(self, filename, records):
        with (self.directory/filename).open('a') as stream:
            for record in records:
                stream.write(json.dumps(_safe_json(record), ensure_ascii=False, allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())

    def generated(self, inputs, prompts, completions, token_ids, step, microstep, generation):
        records, prompt_records = [], []
        for index, (row, prompt, completion, ids) in enumerate(zip(inputs, prompts, completions, token_ids)):
            if isinstance(completion, str):
                text = completion
            elif (isinstance(completion, list) and len(completion) == 1
                  and isinstance(completion[0].get('content'), str)):
                text = completion[0]['content']
            else:
                raise ValueError('Expected the HandVQA text completion contract')
            stage = 'answer' if row['turn_type'] == 'answer' else row['expected_tool']
            # Keep conversation text and image placeholders, never PIL objects.
            messages = []
            for message in prompt:
                content = message['content']
                if isinstance(content, list):
                    content = [{k: part[k] for k in ('type', 'text') if k in part} for part in content]
                messages.append(dict(role=message['role'], content=content))
            identity = dict(question_id=row['question_id'], stage=stage, messages=messages,
                            image_count=len(row.get('images') or []))
            prompt_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            if prompt_id not in self.seen_prompts:
                self.seen_prompts.add(prompt_id)
                prompt_records.append(dict(prompt_id=prompt_id, **identity))
            global_index = self.rank*len(inputs)+index
            group_id = f'{self.session}:{step}:{generation}:{global_index//self.num_generations}'
            record = dict(schema_version=1, session=self.session, pid=os.getpid(), rank=self.rank,
                world_size=self.world_size, policy_step=step, optimizer_update=step+1,
                microstep=microstep, generation=generation, group_id=group_id,
                completion_index=global_index, prompt_id=prompt_id, timestamp=time.time(),
                response=text, completion_token_ids=list(ids),
                reward_parameters=self.parameters)
            record.update({key:row.get(key) for key in ('question_id', 'question_type', 'task',
                'turn_type', 'expected_tool', 'tool_evidence', 'gold_answer', 'option_count', 'gt_output',
                'question','options')})
            records.append(record)
        if prompt_records:
            self.append(f'prompts-rank{self.rank}.jsonl', prompt_records)
        # Persist raw generations before any reward function is executed.
        self.append(f'raw-completions-rank{self.rank}.jsonl', records)
        return records

    def scored(self, records, rewards, advantages):
        if not (len(records) == len(rewards) == len(advantages)):
            raise ValueError('Completion/reward/advantage lengths disagree')
        summaries = []
        for record, reward, advantage in zip(records, rewards, advantages):
            components = reward_components(record['response'], record, self.parameters)
            if not math.isclose(reward, components['computed_reward'], rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError('Logged reward components disagree with the actual training reward')
            if record.get('optimization_skipped'):
                components['optimization_skipped'] = True
            else:
                components['optimization_skipped'] = False
            record.update(reward=reward, advantage=advantage, components=components)
            summaries.append(dict(group_id=record['group_id'], reward=reward,
                                  advantage=advantage, **components))
        self.append(f'completions-rank{self.rank}.jsonl', records)
        return summaries
