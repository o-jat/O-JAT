#!/usr/bin/env python3
"""Compare paired fixed-prompt metrics after both RL diagnostic jobs finish."""
import json
from pathlib import Path
import sys


def report(root):
    root = Path(root)
    result = dict(experiment=str(root), arms={},
                  scope='Recorded SFT training histories; tests training stability, not held-out generalization.',
                  attribution='Joint change of learning rate and tool reward gate; their individual effects are not separated.')
    for arm in ('control', 'candidate'):
        directory = root/arm
        fixed = {}
        for path in directory.glob('fixed-step-*.json'):
            row = json.loads(path.read_text())
            fixed[str(row['step'])] = row['metrics']
        result['arms'][arm] = dict(complete=(directory/'complete.json').is_file(), fixed=fixed)
        checkpoints = list((directory/'run').glob('checkpoint-*/trainer_state.json'))
        if checkpoints:
            path = max(checkpoints, key=lambda p: int(p.parent.name.split('-')[-1]))
            state = json.loads(path.read_text())
            logs = [r for r in state['log_history'] if 'reward' in r]
            result['arms'][arm]['completed_updates'] = state['global_step']
            result['arms'][arm]['training_metrics'] = logs
    arms = result['arms']
    if all(a['complete'] and '32' in a['fixed'] for a in arms.values()):
        if arms['control']['fixed'].get('0') != arms['candidate']['fixed'].get('0'):
            result['assessment'] = 'Baseline evaluations differ; inspect records before attributing a change to training.'
        else:
            old, new = [arms[arm]['fixed']['32']['all'] for arm in ('control', 'candidate')]
            delta = {key:new[key]-old[key] for key in (
                'parser_valid', 'stage_match', 'strict_reward', 'answer_option_accuracy', 'valid_answer_accuracy')}
            result['candidate_minus_control_at_32'] = delta
            if all(delta[k] >= 0 for k in ('parser_valid', 'valid_answer_accuracy')) and any(
                    delta[k] > 0 for k in ('parser_valid', 'valid_answer_accuracy')):
                result['assessment'] = 'Candidate improves format validity and/or valid-answer accuracy in this bounded diagnostic.'
            elif any(delta[k] < 0 for k in ('parser_valid', 'valid_answer_accuracy')):
                result['assessment'] = 'Candidate does not consistently improve this bounded diagnostic; inspect stage metrics.'
            else:
                result['assessment'] = 'No measurable change in format validity or valid-answer accuracy on these fixed records.'
    else:
        result['assessment'] = 'Comparison incomplete; no improvement claim is supported yet.'
    (root/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='arms'}, indent=2))
    return result


if __name__ == '__main__':
    report(sys.argv[1])
