"""Route separate vision processes without changing evidence cache identities."""
import copy
import os
import sys


def device_pair(cfg):
    settings = cfg.get('distillation', {})
    pair = tuple(settings.get(key) for key in ('sam3_gpu', 'tracking_gpu'))
    if pair == (None, None):
        return None
    if any(type(value) is not int or value < 0 for value in pair):
        raise ValueError('Set sam3_gpu and tracking_gpu to nonnegative integer device indices.')
    return pair


def without_device_settings(cfg):
    result = copy.deepcopy(cfg)
    for key in ('sam3_gpu', 'tracking_gpu'):
        result.get('distillation', {}).pop(key, None)
    return result


def stage_environment(cfg, stage, base=None):
    env = dict(os.environ if base is None else base)
    pair = device_pair(cfg)
    if pair is not None:
        if stage not in ('sam3', 'tracking'):
            raise ValueError('The GPU stage must be sam3 or tracking.')
        env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        env['CUDA_VISIBLE_DEVICES'] = str(pair[stage == 'tracking'])
        env['OVAD_TRACKING_GPU'] = str(pair[1])
    return env


def configure_devices(cfg):
    if device_pair(cfg) is None:
        return
    env = stage_environment(cfg, 'sam3')
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        if any(os.environ.get(k) != env[k] for k in ('CUDA_DEVICE_ORDER', 'CUDA_VISIBLE_DEVICES')):
            raise RuntimeError('CUDA is initialized. Start a new process to change GPU placement.')
    for key in ('CUDA_DEVICE_ORDER', 'CUDA_VISIBLE_DEVICES', 'OVAD_TRACKING_GPU'):
        os.environ[key] = env[key]


def worker_environment(wid, gpus, base=None):
    env = dict(os.environ if base is None else base)
    pinned = env.get('OVAD_TRACKING_GPU')
    if pinned is not None:
        if len(gpus) != 1 or wid != 0:
            raise ValueError('Pinned tracking requires exactly one worker.')
        env['CUDA_VISIBLE_DEVICES'] = pinned
    else:
        env['CUDA_VISIBLE_DEVICES'] = str(gpus[wid])
    return env
