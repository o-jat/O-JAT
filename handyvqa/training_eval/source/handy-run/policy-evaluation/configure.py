#!/usr/bin/env python3
"""Set destination paths for the transferred SFT/RL evaluation pipeline."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('policy-model', 'test-dir', 'qwen-model', 'stage2-model', 'tool-weights', 'worker-python', 'output'):
        p.add_argument('--'+key, required=True, type=Path)
    args = p.parse_args()
    tools = json.loads((ROOT/'config/tools.original.json').read_text())
    tools.update(python=str(args.worker_python.absolute()), repo=str(ROOT/'code/TubeletGraph'),
                 thirdparty_root=str(ROOT/'thirdparty'), graph_config=str(ROOT/'config/graph-config.yaml'),
                 qwen_model=str(args.qwen_model.resolve()), stage2_model=str(args.stage2_model.resolve()),
                 state_change_cache_dir=str(args.output.resolve().parent/'state-change-cache'))
    for key in ('sam3_checkpoint','sam2_checkpoint','cropformer_checkpoint','fcclip_checkpoint','clip_checkpoint'):
        tools[key] = str(args.tool_weights.resolve()/Path(tools[key]).name)
    tools_path = ROOT/'config/tools.json'
    tools_path.write_text(json.dumps(tools, indent=2)+'\n')
    config = dict(model=str(args.policy_model.resolve()), test_dir=str(args.test_dir.resolve()),
                  tools_config=str(tools_path), output=str(args.output.resolve()),
                  max_turns=8, max_new_tokens=2048, question_timeout_seconds=1800)
    destination = ROOT/'config/evaluation.json'
    destination.write_text(json.dumps(config, indent=2)+'\n')
    print(destination)


if __name__ == '__main__':
    main()
