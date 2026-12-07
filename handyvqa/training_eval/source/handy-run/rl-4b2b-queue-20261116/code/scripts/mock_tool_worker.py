"""Mock observations for the local workflow test ONLY. Never loads GPU models."""
import argparse
import json
from pathlib import Path
import os

from gu_sft.rollout import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request', required=True)
    p.add_argument('--response', required=True)
    a = p.parse_args()
    request = json.loads(Path(a.request).read_text())
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'MOCK-TOOLS'
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    assert Path(request['row']['input']).is_file()
    state = Path(request['work']) / 'MOCK-recognized.json'
    name = request['tool']
    if name == 'segment':
        atomic_json(state, {'simulation_only': True})
        value = ['MOCK_OBJECT']
    elif name == 'narrate':
        value = dict(narrate='MOCK narrate', grounding=dict(recognized_objects=['MOCK_OBJECT'],
                     scene_description='MOCK scene', question_relevant_entities=['MOCK_OBJECT'],
                     relevant_interactions=['MOCK interaction']))
    elif name == 'track':
        if not state.exists():
            atomic_json(a.response, {'error': 'MOCK track requires segment first'})
            raise SystemExit(1)
        value = dict(overall_description='MOCK tracking observation', transition_status='none')
    else:
        raise ValueError('Unknown mocked tool')
    atomic_json(a.response, {'observation': value, 'simulation_only': True})


if __name__ == '__main__':
    main()
