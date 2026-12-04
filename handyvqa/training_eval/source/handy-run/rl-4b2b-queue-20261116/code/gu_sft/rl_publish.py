"""Publish only the completed model export, without optimizer or rollout files."""
import json
import os
from pathlib import Path
import time


EXPORT_METADATA = {
    'config.json', 'generation_config.json', 'gu_sft_config.json',
    'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
    'added_tokens.json', 'vocab.json', 'merges.txt', 'tokenizer.model',
    'preprocessor_config.json', 'processor_config.json',
    'video_preprocessor_config.json', 'chat_template.json', 'chat_template.jinja',
    'adapter_config.json', 'README.md',
}


def export_files(final_dir):
    """Reject incomplete exports and construct an explicit upload allowlist."""
    final = Path(final_dir)
    index = final / 'model.safetensors.index.json'
    if index.is_file():
        mapping = json.loads(index.read_text()).get('weight_map', {})
        if not mapping:
            raise ValueError('Final export has an empty weight index')
        weights = set(mapping.values())
        weights.add(index.name)
    elif (final / 'model.safetensors').is_file():
        weights = {'model.safetensors'}
    elif (final / 'adapter_model.safetensors').is_file():
        weights = {'adapter_model.safetensors', 'adapter_config.json'}
    else:
        raise ValueError('Final export has no safetensors model weights')
    required = weights | {'tokenizer_config.json', 'preprocessor_config.json'}
    if 'adapter_model.safetensors' not in weights:
        required.add('config.json')
    for name in required:
        if (not isinstance(name, str) or Path(name).name != name
                or not (final / name).is_file() or (final / name).stat().st_size == 0):
            raise ValueError(f'Missing or invalid final export file: {name}')
    return sorted(required | {name for name in EXPORT_METADATA if (final / name).is_file()})


def _write_status(path, values):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(values, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def publish_final_model(final_dir, repo_id, token=None, api=None, attempts=3, sleep=time.sleep):
    """Upload after final export; a failed push leaves all local weights intact."""
    final = Path(final_dir)
    names = export_files(final)
    if not repo_id or '/' not in repo_id:
        raise ValueError('A Hugging Face model repository ID is required')
    if attempts < 1:
        raise ValueError('Upload attempts must be positive')
    if api is None:
        from huggingface_hub import HfApi, configure_http_backend, constants
        # The training launcher deliberately enables offline model loading.
        # Publication is an explicit post-training network operation. Clear
        # both the cached offline flag and sessions with an OfflineAdapter.
        os.environ['HF_HUB_OFFLINE'] = '0'
        constants.HF_HUB_OFFLINE = False
        configure_http_backend()
        api = HfApi(token=token)
    status_path = final.parent / 'hf-upload.json'
    base = dict(repo_id=repo_id, export_directory=str(final), files=names,
                bytes=sum((final / name).stat().st_size for name in names))
    for attempt in range(1, attempts + 1):
        _write_status(status_path, dict(base, status='uploading', attempt=attempt))
        try:
            commit = api.upload_folder(
                repo_id=repo_id, repo_type='model', folder_path=str(final),
                path_in_repo='', allow_patterns=names,
                commit_message='Publish final HanDyVQA GRPO model after completed training',
            )
            result = dict(base, status='complete', attempt=attempt,
                          commit_sha=commit.oid, commit_url=commit.commit_url)
            _write_status(status_path, result)
            return result
        except Exception as exc:
            _write_status(status_path, dict(base, status='failed', attempt=attempt,
                                           error_type=type(exc).__name__))
            if attempt == attempts:
                raise RuntimeError(
                    f'Final model is saved at {final}, but upload to {repo_id} failed. '
                    'Check Hugging Face write access and retry scripts/publish_rl_final.py; '
                    'training does not need to be repeated.'
                ) from exc
            sleep(min(2 ** attempt, 30))


def save_and_publish_final_model(trainer, processor, output_dir, visual_settings=None,
                                 repo_id=None, token=None, api=None):
    """Complete the distributed save before the single-rank network upload."""
    final = Path(output_dir) / 'final'
    trainer.save_model(str(final))
    if trainer.is_world_process_zero():
        processor.save_pretrained(str(final))
        if visual_settings is not None:
            (final / 'gu_sft_config.json').write_text(json.dumps(visual_settings, indent=2) + '\n')
    trainer.accelerator.wait_for_everyone()
    # Other ranks can exit; do not leave them in a collective during an upload
    # that may last longer than the training process-group timeout.
    if repo_id and trainer.is_world_process_zero():
        return publish_final_model(final, repo_id, token=token, api=api)
    return None
