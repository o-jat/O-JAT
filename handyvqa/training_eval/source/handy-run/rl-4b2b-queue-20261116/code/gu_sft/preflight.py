"""Fail-closed GPU readiness: exact tool Python, actual device_map load and real tools."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .rollout import atomic_json, load_test_prompts, sha256, tools_identity, require_single_answer_dataset
from .tool_backend import ProcessToolBackend, check_config, run_process, tool_environment

PINNED = {'accelerate': '1.11.0', 'qwen-vl-utils': '0.0.14'}


def signature(config):
    code = Path(__file__).parent
    return dict(tools=tools_identity(config), python=config['python'],
                code={p.name: sha256(p) for p in sorted(code.glob('*.py'))})


def verify(report_path, config):
    if not report_path:
        raise ValueError('Formal evaluation requires --preflight-report from a real GPU smoke')
    report = json.loads(Path(report_path).read_text())
    if report.get('passed') is not True or report.get('signature') != signature(config):
        raise ValueError('GPU preflight failed or code/config changed after validation')
    if report.get('tool_order') != ['segment', 'track', 'narrate'] or not report.get('device_map_load_passed'):
        raise ValueError('Incomplete actual-model/tool startup verification')


def actual_load(config, destination):
    import torch
    from qwen_manager import QwenSingleton
    for name, expected in PINNED.items():
        if importlib.metadata.version(name) != expected:
            raise RuntimeError(f'{name} must be {expected}')
    # Exercise an actual local CUDA load even when runtime calls use resident RPC.
    os.environ['HANDY_PREFLIGHT_LOCAL_LOAD'] = '1'
    model, processor = QwenSingleton.get_model_and_processor()
    mapping = getattr(model, 'hf_device_map', {})
    if not mapping or model.get_input_embeddings().weight.device.type != 'cuda':
        raise RuntimeError('Actual Qwen device_map load did not place the model on CUDA')
    atomic_json(destination, dict(passed=True, python=sys.executable,
        model_path=os.environ['QWEN_MODEL_PATH'], device_map={k:str(v) for k,v in mapping.items()},
        dependencies={k:importlib.metadata.version(k) for k in PINNED},
        gpu=torch.cuda.get_device_name(0)))
    QwenSingleton.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tools-config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--tool-gpu')
    p.add_argument('--test-dir')
    p.add_argument('--question-id')
    p.add_argument('--load-only', action='store_true')
    args = p.parse_args()
    config = json.loads(Path(args.tools_config).read_text())
    if args.load_only:
        actual_load(config, Path(args.output))
        return
    allowed = require_single_answer_dataset(args.test_dir)
    if args.question_id not in allowed:
        raise ValueError('Startup sample must belong to the single-answer dataset')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(passed=False, signature=signature(config), tool_order=[])
    try:
        env = tool_environment(config, args.tool_gpu)
        freeze = subprocess.run([config['python'], '-m', 'pip', 'freeze'], env=env,
                                check=True, capture_output=True, text=True)
        (out/'pip-freeze.txt').write_text(freeze.stdout)
        check = check_config(config)
        atomic_json(out/'imports.json', check)
        if not check['ready']:
            raise RuntimeError('Tool dependency preflight failed: ' + '; '.join(check['missing']))
        run_process([config['python'], '-m', 'gu_sft.preflight', '--tools-config', args.tools_config,
                     '--output', str(out/'device-map.json'), '--load-only'],
                    env=env, cwd=out, log=out/'device-map.log', timeout=600)
        loaded = json.loads((out/'device-map.json').read_text())
        if not loaded.get('passed') or loaded.get('model_path') != config['qwen_model']:
            raise RuntimeError('Unexpected Qwen device_map model')
        report['device_map_load_passed'] = True
        row = next(r for r in load_test_prompts(args.test_dir) if r['question_id'] == args.question_id)
        report['smoke_question_id'] = row['question_id']
        smoke = out/'tools'; smoke.mkdir()
        backend = ProcessToolBackend(dict(config, keep_artifacts=True), row, smoke, args.tool_gpu)
        deadline = time.monotonic() + 3600
        objects = None
        for name in ['segment', 'track', 'narrate']:
            arguments = {'num_scan_frames': 1} if name == 'segment' else {'fps': 3} if name == 'track' else {'objects': objects}
            observation = backend.call(name, arguments, deadline=deadline)
            report['tool_order'].append(name)
            if isinstance(observation, dict) and (observation.get('status') == 'failure' or observation.get('parse_failures')):
                raise RuntimeError(f'{name} smoke failed: {observation}')
            if name == 'segment':
                objects = observation
                state = json.loads((backend.work/'state.json').read_text())
                if not objects or not state.get('mask'):
                    raise RuntimeError('segment smoke did not produce a usable mask')
        report['passed'] = True
    except BaseException as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic()-started
        atomic_json(out/'report.json', report)


if __name__ == '__main__':
    main()
