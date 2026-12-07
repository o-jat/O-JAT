"""Paper objective: additive independent tool components; gated report judging."""
import math

from TubeletGraph.vlm_response import loads as strict_json
from .data import parse_action
from .rl_data import format_reward, valid_tool_call
from .rl_judge import judge_input,validate_receipt

PREREQUISITES = {'segment':set(),'narrate':{'segment'},'track':{'segment','narrate'}}


def tool_components(text,evidence):
    payload = None
    if isinstance(text,str) and text.count('<tool>') == text.count('</tool>') == 1:
        try:
            payload = strict_json(text.split('<tool>',1)[1].split('</tool>',1)[0])
        except (ValueError,TypeError):
            pass
    name = payload.get('name') if isinstance(payload,dict) else None
    recognized = isinstance(name,str) and name in PREREQUISITES
    return dict(r_format=float(format_reward(text,'tool')),
                r_tool_call=float(isinstance(payload,dict) and set(payload)=={'name','arguments'}
                                  and valid_tool_call(payload)),
                r_tool_order=float(recognized and PREREQUISITES[name].issubset(set(evidence or []))))


def tool_score(text,evidence,alpha1=.4,alpha2=.3):
    if not (math.isfinite(alpha1) and math.isfinite(alpha2)
            and 0 <= alpha1 <= 1 and 0 <= alpha2 <= 1 and alpha1+alpha2 <= 1):
        raise ValueError('Tool weights must be nonnegative and sum to at most one')
    c = tool_components(text,evidence)
    return alpha1*c['r_format']+alpha2*c['r_tool_call']+(1-alpha1-alpha2)*c['r_tool_order']


def answer_payload(text,option_count):
    try:
        kind,payload = parse_action(text,option_count)
        return payload if kind=='answer' else None
    except (ValueError,TypeError):
        return None


def paper_batch_rewards(texts,rows,judge,alpha1=.4,alpha2=.3):
    if len(texts)!=len(rows):
        raise ValueError('Completion/metadata counts differ')
    rewards = [0.]*len(texts)
    receipts = [None]*len(texts)
    requests,indices = [],[]
    for i,(text,row) in enumerate(zip(texts,rows)):
        if row['turn_type']=='tool':
            rewards[i] = tool_score(text,row.get('tool_evidence'),alpha1,alpha2)
        else:
            payload = answer_payload(text,row['option_count'])
            if payload is not None:
                requests.append(judge_input(row['question'],row['options'],row['gold_answer'],payload['report']))
                indices.append(i)
    if requests:
        if judge is None:
            raise ValueError('Paper final-answer rewards require a frozen report judge; no binary fallback')
        results = judge.score_many(requests)
        if len(results)!=len(requests):
            raise ValueError('Judge returned the wrong result count')
        for i,item,result in zip(indices,requests,results):
            score = validate_receipt(item,result,judge.configuration)
            # Placeholder for logging only. The trainer excludes this entire
            # prompt group from the loss when no judge score is available.
            rewards[i] = 0. if score is None else score
            receipts[i] = result
    if judge is not None:
        judge.last_results = receipts
    return rewards


def paper_reward_components(text,row,parameters):
    from .rl_logging import reward_components
    # Legacy diagnostics are kept for old saved runs, but do not determine
    # the new objective. Remove a new receipt before legacy binary auditing.
    legacy = reward_components(text,row,{})
    if row['turn_type']=='tool':
        parts = tool_components(text,row.get('tool_evidence'))
        legacy.update(parts,computed_reward=tool_score(text,row.get('tool_evidence'),
                      parameters.get('alpha1',.4),parameters.get('alpha2',.3)),r_correctness=None)
        legacy['prerequisites_present'] = bool(parts['r_tool_order'])
    else:
        payload = answer_payload(text,row['option_count'])
        correctness = 0.
        if payload is not None:
            item = judge_input(row['question'],row['options'],row['gold_answer'],payload['report'])
            correctness = validate_receipt(item,row['judge_result'],parameters['judge_configuration'])
        gate = float(format_reward(text,'answer'))
        legacy.update(r_format=gate,r_correctness=correctness,
                      judge_available=(correctness is not None) if payload is not None else None,
                      computed_reward=gate*(correctness or 0.),r_tool_call=None,r_tool_order=None)
    return legacy


def paper_reward_selftest():
    segment = '<think>Scan.</think><tool>{"name":"segment","arguments":{"num_scan_frames":1}}</tool>'
    track = '<think>Track.</think><tool>{"name":"track","arguments":{"fps":4}}</tool>'
    assert math.isclose(tool_score(segment,[]),1.)
    assert math.isclose(tool_score(track,[]),.7)
    assert math.isclose(tool_score(track,['segment','narrate']),1.)
    assert math.isclose(tool_score(track.replace('"fps":4','"fps":"4"'),['segment','narrate']),.7)
    assert math.isclose(tool_score('<think>Think.</think><tool>{broken}</tool>',[]),.4)
    assert math.isclose(tool_score(segment.replace('<think>Scan.</think>',''),[]),.6)
    answer = '<think>Evidence.</think><answer>{"report":"A ball is on the table.","answer":1,"confidence":0.9}</answer>'
    assert answer_payload(answer,2)['report']=='A ball is on the table.'
    assert answer_payload(answer.replace('<think>Evidence.</think>',''),2) is None
    print('Paper tool components and final-answer format gate self-test passed')
