#!/usr/bin/env python3
"""Verify two-rank checkpoint restoration from the RL smoke-test records."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    peaks = {}
    checks = []
    for rank in range(2):
        phases = {}
        for phase in ('initial','resumed'):
            path = args.directory / f'{phase}-rank{rank}.jsonl'
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            assert rows[-1]['event'] == 'process_finished', (rank,phase,'process did not finish')
            assert all(r['world_size']==2 for r in rows), (rank,phase,'wrong world size')
            phases[phase] = rows
        before = next(r for r in phases['initial'] if r['event']=='step_end' and r['step']==1)
        restored = next(r for r in phases['resumed'] if r['event']=='train_begin')
        after = next(r for r in phases['resumed'] if r['event']=='step_end' and r['step']==2)
        assert restored['step']==1 and restored['zero_stage']==3
        for field in ('policy','reference','optimizer','scheduler'):
            assert before[field] == restored[field], (rank,field,'restored state differs')
        assert before['optimizer']['states'], (rank,'missing optimizer states')
        assert all(s['step']==1 for s in restored['optimizer']['states'])
        assert all(s['step']==2 for s in after['optimizer']['states'])
        assert after['reference']==before['reference'], (rank,'reference changed')
        assert any(r['event']=='checkpoint_saved' and r['step']==2 for r in phases['resumed'])
        combined = phases['initial'] + phases['resumed']
        rollouts = [r for r in combined if r['event']=='rollout']
        peaks[rank] = dict(allocated_gib=max(r['peak_allocated_gib'] for r in combined),
                          reserved_gib=max(r['peak_reserved_gib'] for r in combined),
                          max_prompt_tokens=max(max(r['prompt_tokens']) for r in rollouts),
                          max_completion_tokens=max(max(r['completion_tokens']) for r in rollouts),
                          turn_types=sorted({t for r in rollouts for t in r['turns']}))
        checks.append(dict(rank=rank,world_size=2,zero_stage=3,restored_step=1,finished_step=2,
                           sampled_policy_shards_match=True,sampled_adam_moments_match=True,
                           scheduler_matches=True,reference_unchanged=True))
    checkpoint = args.directory/'run/checkpoint-2'
    state=json.loads((checkpoint/'trainer_state.json').read_text())
    assert state['global_step']==2
    assert (args.directory/'run/final/model.safetensors.index.json').is_file()
    result=dict(status='passed',checks=checks,peaks=peaks,
                checkpoint=str(checkpoint),final_export=str(args.directory/'run/final'),
                comparison='Optimizer step counters and scheduler state, plus sampled parameter and Adam tensor hashes; not a full bitwise comparison.')
    (args.directory/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
