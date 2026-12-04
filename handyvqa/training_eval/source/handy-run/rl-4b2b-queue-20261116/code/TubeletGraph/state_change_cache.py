"""Content-addressed cache of successfully parsed pairwise VLM responses."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def cache_path(directory, metadata, images):
    if not directory:
        return None
    model = Path(metadata.get('model_path') or '')
    # Include checkpoint and processor identity so replacing weights at the same
    # path cannot silently reuse an earlier model's answers.
    identity = []
    if model.is_dir():
        for path in sorted(model.iterdir()):
            if path.suffix in ('.json', '.safetensors', '.bin', '.py', '.jinja'):
                stat = path.stat()
                identity.append((path.name, stat.st_size, stat.st_mtime_ns))
    key_metadata = {k: v for k, v in metadata.items() if k != 'tool_call_id'}
    digest = hashlib.sha256(json.dumps(dict(version=1, metadata=key_metadata, weights=identity),
                                     sort_keys=True).encode())
    root = Path(__file__).resolve().parent
    for relative in ('qwen_manager.py', 'TubeletGraph/vlm/prompt_vlm.py'):
        digest.update((root / relative).read_bytes())
    for image in images:
        digest.update(str((image.shape, str(image.dtype))).encode())
        digest.update(image.tobytes())
    return Path(directory) / (digest.hexdigest() + '.json')


def read_response(path):
    if path is None:
        return None
    try:
        value = json.loads(path.read_text())
        return value['raw_response'] if isinstance(value.get('raw_response'), str) else None
    except (FileNotFoundError, ValueError, KeyError):
        return None


def save_response(path, raw):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.stem, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(dict(raw_response=raw), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
