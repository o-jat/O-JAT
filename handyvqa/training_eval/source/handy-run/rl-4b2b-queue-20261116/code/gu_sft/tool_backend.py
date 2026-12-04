"""Isolated local tool processes; no shared VAD output directories or API calls."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from .rollout import atomic_json


class ToolTimeout(RuntimeError):
    failure_kind = "tool_timeout"


class AnswerReserve(RuntimeError):
    failure_kind = "answer_reserve"


class ToolExecutionError(RuntimeError):
    def __init__(self, payload):
        super().__init__(payload['error'])
        self.failure_kind = payload.get('failure_kind', 'execution')
        self.diagnostics = payload.get('diagnostics', [])


def thirdparty_root(config):
    return Path(config.get('thirdparty_root', str(Path(config['repo']) / 'thirdparty')))


def tool_environment(config, gpu):
    """Reuse local CV source packages without switching the HanDyVQA/Qwen adapter."""
    root = thirdparty_root(config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, QWEN_MODEL_PATH=config['qwen_model'],
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONNOUSERSITE='1',
               TOKENIZERS_PARALLELISM='false', QWEN_DEVICE_MAP='cuda:0',
               HANDY_STRICT_TOOL_ERRORS='1',
               HANDY_RESPONSE_ERROR_POLICY=os.environ.get('RESPONSE_ERROR_POLICY', 'stop'))
    env['PATH'] = str(Path(config['python']).parent) + os.pathsep + env.get('PATH', '')
    env['HANDY_STATE_CHANGE_CACHE_DIR'] = config.get('state_change_cache_dir', '')
    env['PYTHONPATH'] = os.pathsep.join((str(Path(__file__).resolve().parents[1]), config['repo'],
                                        str(root / 'detectron2'), str(root / 'sam2'), str(root / 'sam3')))
    return env


def run_process(command, *, env, cwd, log, timeout):
    """Terminate the entire tool process tree on timeout or interruption."""
    with Path(log).open('w') as stream:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except BaseException as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise ToolTimeout(f'Tool exceeded {timeout:.3f}s; process group {process.pid} killed; log: {log}') from exc
            raise
    if code:
        raise RuntimeError(f'Tool subprocess exited {code}; diagnostic log: {log}')


def check_config(config):
    missing = []
    required = ('python', 'repo', 'graph_config', 'qwen_model', 'stage2_model', 'sam3_checkpoint',
                'sam2_checkpoint', 'cropformer_checkpoint', 'fcclip_checkpoint', 'clip_checkpoint')
    for key in required:
        path = config.get(key)
        if (not isinstance(path, str) or not Path(path).is_absolute()
                or not (Path(path).is_dir() if key in ('repo', 'qwen_model', 'stage2_model') else Path(path).is_file())):
            missing.append(f'{key}: missing absolute path {path!r}')
    if config.get('qwen_model') and not (Path(config['qwen_model']) / 'config.json').is_file():
        missing.append('qwen_model must be a complete local model')
    if config.get('stage2_model') and not (Path(config['stage2_model']) / 'config.json').is_file():
        missing.append('stage2_model must be a complete local model')
    if config.get('stage2_model') == config.get('qwen_model') and config.get('stage2_variant') != 'original':
        missing.append('Use a general instruction model for graph/caption/recognition, separate from stage2_model')
    timeout = config.get('timeout_seconds', 3600)
    for key in ('tracking_source_stride', 'state_change_sample_interval', 'grounding_frame_interval'):
        if key in config and (type(config[key]) is not int or config[key] < 1):
            missing.append(f'{key} must be a positive integer')
    if type(config.get('question_relevant_objects', False)) is not bool:
        missing.append('question_relevant_objects must be boolean')
    cache = config.get('state_change_cache_dir', '')
    if not isinstance(cache, str) or (cache and not Path(cache).is_absolute()):
        missing.append('state_change_cache_dir must be an absolute path or empty')
    if type(timeout) not in (int, float) or not 0 < timeout <= 86400:
        missing.append('timeout_seconds must be in (0,86400]')
    repo = Path(config.get('repo', '.'))
    for relative in ('annotate/vlm_mask_grounded_org.py', 'TubeletGraph/vlm/prompt_vlm.py'):
        if not (repo / relative).is_file():
            missing.append(f'Missing tool code/config: {repo / relative}')
    vendor = thirdparty_root(dict(config, repo=str(repo)))
    if not vendor.is_absolute() or not vendor.is_dir():
        missing.append(f'Missing absolute thirdparty_root: {vendor}')
    for relative in ('Entity/Entityv2/CropFormer/configs/entityv2/entity_segmentation/cropformer_hornet_3x.yaml',
                     'fc-clip/configs/coco/panoptic-segmentation/fcclip/fcclip_convnext_large_eval_ade20k.yaml',
                     'sam2/sam2/build_sam.py', 'sam3/sam3/model_builder.py', 'detectron2/detectron2/__init__.py'):
        if not (vendor / relative).is_file():
            missing.append(f'Missing CV source/config: {vendor / relative}')
    imports = {}
    if Path(config.get('python', '')).is_file():
        probe = """import importlib, json, sys
sys.path[:0] = json.loads(sys.argv[1])
out = {}
for name in json.loads(sys.argv[2]):
    try:
        importlib.import_module(name)
        out[name] = 'ok'
    except Exception as e:
        out[name] = type(e).__name__ + ': ' + str(e)
print('HANDY_PROBE=' + json.dumps(out))
"""
        env = tool_environment(dict(config, repo=str(repo), qwen_model=config.get('qwen_model', '')), '')
        # Separate processes avoid colliding Detectron2 registries and predictor modules.
        groups = [
            ('core', [], ['torch', 'transformers', 'cv2', 'omegaconf', 'pycocotools.mask',
                         'detectron2._C', 'sam2._C', 'MultiScaleDeformableAttention',
                         'sam2.build_sam', 'sam3.model_builder', 'sam3.model.sam3_image_processor',
                         'open_clip', 'scipy', 'skimage', 'openai', 'qwen_manager']),
            ('cropformer', [str(vendor / 'Entity/Entityv2/CropFormer/demo_cropformer'),
                           str(vendor / 'Entity/Entityv2/CropFormer')], ['mask2former', 'predictor']),
            ('fcclip', [str(vendor / 'fc-clip/demo'), str(vendor / 'fc-clip')], ['fcclip', 'predictor']),
        ]
        for group, paths, modules in groups:
            try:
                completed = subprocess.run([config['python'], '-c', probe, json.dumps(paths), json.dumps(modules)],
                                           env=env, capture_output=True, text=True, timeout=120)
                lines = [s for s in completed.stdout.splitlines() if s.startswith('HANDY_PROBE=')]
                if completed.returncode or not lines:
                    missing.append(f'Tool Python {group} probe failed: ' + completed.stderr[-500:])
                else:
                    results = json.loads(lines[-1].split('=', 1)[1])
                    imports.update({f'{group}/{k}': v for k, v in results.items()})
                    missing.extend(f'Import {group}/{k}: {v}' for k, v in results.items() if v != 'ok')
            except (OSError, subprocess.TimeoutExpired) as exc:
                missing.append(f'Tool Python {group} probe failed: {exc}')
    return dict(ready=not missing, missing=missing, imports=imports,
                gpu_execution_verified=False)


class ProcessToolBackend:
    def __init__(self, config, row, directory, gpu):
        self.config = config
        self.row = {k: row[k] for k in ('question_id', 'input', 'instruction')}
        self.directory = Path(directory)
        self.work = self.directory / 'work'
        self.work.mkdir()
        self.gpu = gpu
        self.count = 0

    def call(self, name, arguments, *, phase=None, deadline=None):
        if deadline is None:
            raise ValueError("A whole-question monotonic deadline is required")
        started = time.monotonic()
        timeout = min(1800 if name == "track" else 600, deadline - started - 120)
        if timeout <= 0:
            raise AnswerReserve("Remaining time reserved for final answer; tool not executed")
        self.count += 1
        stem = f'tool-{self.count:03d}-{name}'
        request = self.directory / (stem + '.request.json')
        response = self.directory / (stem + '.response.json')
        log = self.directory / (stem + '.log')
        atomic_json(request, dict(config=self.config, row=self.row, tool=name, arguments=arguments,
                                  work=str(self.work), call_id=stem, phase=phase,
                                  deadline_monotonic=deadline, tool_timeout_seconds=timeout))
        env = tool_environment(self.config, self.gpu)
        env.update(HANDY_SAMPLE_ID=self.row['question_id'], HANDY_TOOL_NAME=name, HANDY_TOOL_CALL_ID=stem,
                   HANDY_VLM_LOG_DIR=str((self.directory / (stem + '.vlm')).resolve()),
                   HANDY_STATE_CHANGE_LOG_DIR=str((self.directory / (stem + '.state-change')).resolve()))
        self.last_env, self.last_response, self.last_log = env, response, log
        try:
            run_process([self.config['python'], '-m', 'gu_sft.tool_worker', '--request', str(request),
                         '--response', str(response)], env=env, cwd=self.work, log=log,
                        timeout=max(.001, min(timeout, deadline-time.monotonic()-120)))
        except ToolTimeout as exc:
            payload = dict(error=str(exc), failure_kind='tool_timeout', status='failure',
                           timeout_seconds=timeout, elapsed_seconds=time.monotonic()-started, retried=False)
            atomic_json(response, payload)
            raise
        except RuntimeError:
            if response.is_file():
                payload = json.loads(response.read_text())
                if payload.get('error'):
                    raise ToolExecutionError(payload) from None
            raise
        finally:
            atomic_json(self.directory / (stem + '.timing.json'), dict(
                started_monotonic=started, deadline_monotonic=deadline, timeout_seconds=timeout,
                elapsed_seconds=time.monotonic()-started))
        payload = json.loads(response.read_text())
        if 'error' in payload:
            raise ToolExecutionError(payload)
        return payload['observation']

    def close(self):
        if not self.config.get('keep_artifacts', False):
            # Only this newly created attempt's disposable work tree is removed.
            shutil.rmtree(self.work)
