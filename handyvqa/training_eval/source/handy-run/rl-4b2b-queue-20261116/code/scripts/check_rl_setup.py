#!/usr/bin/env python3
"""CPU-only HandVQA reward, dataset and prompt audit; no model weights loaded."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoProcessor
from trl.data_utils import prepare_multimodal_messages, maybe_apply_chat_template
from gu_sft.data import read_data, audit
from gu_sft.rl_data import answer_metadata, history_evidence, vision_settings, sample_questions
from gu_sft.vision import make_frame_loader, processor_image_kwargs, messages_for
from training import rl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    rows = read_data(args.data)
    audit(rows)
    settings = vision_settings(args.model)
    counts = Counter()
    constant_recog_rewards = Counter()
    constant_recog = '<think>Scan.</think><tool>{"name":"segment","arguments":{"num_scan_frames":1}}</tool>'
    selected = {}
    for i, row in enumerate(rows):
        is_answer = row['_stage'] == 'answer'
        gold, count = answer_metadata(row) if is_answer else (None, None)
        kwargs = dict(task=['handyvqa'],turn_type=['answer' if is_answer else 'tool'],
                      expected_tool=[row['_stage'] if not is_answer else ''],
                      gold_answer=[gold], option_count=[count], tool_evidence=[history_evidence(row['history'])])
        reward = rl.reward_func([None], [row['output']], **kwargs)[0]
        if abs(reward - 1) > 1e-9:
            raise AssertionError((row['question_id'],row['_stage'],reward))
        if is_answer:
            kwargs['gold_answer'] = [(gold+1)%count]
            assert rl.reward_func([None], [row['output']], **kwargs) == [0.2]
        else:
            constant_reward = rl.reward_func([None], [constant_recog], **kwargs)[0]
            assert constant_reward == (1.0 if row['_stage'] == 'segment' else .2)
            constant_recog_rewards[f"{row['_stage']}:{constant_reward}"] += 1
        counts[row['_stage']] += 1
        selected.setdefault(row['question_type'],row['question_id'])
    parsed = [dict(lineno=i,row=r,turn_type='answer' if r['_stage']=='answer' else 'tool') for i,r in enumerate(rows)]
    subset = sample_questions(parsed,580,1,42)
    balanced = dict(Counter(e['row']['question_type'] for e in subset))
    assert set(balanced.values()) == {145}
    assert len(sample_questions(parsed,0,1,42)) == 750

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, **processor_image_kwargs(settings))
    processor.tokenizer.padding_side = 'left'
    loader = make_frame_loader(settings)
    rl._FRAME_CACHE_DIR = args.cache
    reports = []
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / 'sample.jsonl'
        chosen = [r for r in rows if r['question_id'] in selected.values()]
        source.write_text(''.join(json.dumps(r)+'\n' for r in chosen))
        dataset = rl.build_dataset(str(source),8,512,answer_frac=.25,task='handyvqa',visual_settings=settings)
        for r, encoded in zip(chosen,dataset):
            assert encoded['expected_tool'] == (r['_stage'] if r['_stage'] != 'answer' else '')
            metadata = {key: [encoded[key]] for key in (
                'task','turn_type','expected_tool','gold_answer','option_count','tool_evidence')}
            assert abs(rl.reward_func([None], [r['output']], **metadata)[0] - 1) < 1e-9
            prompt = deepcopy(encoded['prompt'])
            prepare_multimodal_messages(prompt, num_images=len(encoded['images']))
            actual_text = maybe_apply_chat_template({'prompt':prompt}, processor)['prompt']
            expected_text = processor.apply_chat_template(messages_for(r,loader(r['input'])), tokenize=False, add_generation_prompt=True)
            assert actual_text == expected_text, (r['question_id'],r['_stage'],'template mismatch')
            actual = processor(text=[actual_text],images=encoded['images'],padding=True,return_tensors='pt')
            expected = processor(text=[expected_text],images=loader(r['input']),padding=True,return_tensors='pt')
            assert set(actual) == set(expected)
            for key in actual:
                assert torch.equal(actual[key],expected[key]), (r['question_id'],r['_stage'],key)
            reports.append(dict(question_id=r['question_id'],stage=r['_stage'],frames=len(encoded['images']),tokens=len(actual['input_ids'][0])))
    report = dict(rows=len(rows),gold_rewards=dict(counts),constant_recog_rewards=dict(constant_recog_rewards),
                  balanced_580=balanced,visual_settings=settings,
                  context='supplied_history',pixel_and_prompt_checks=reports,
                  gpu_execution=False)
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='pixel_and_prompt_checks'},indent=2))
    print(f'Exact SFT/TRL prompt and tensor comparisons passed: {len(reports)}')


if __name__ == '__main__':
    main()
