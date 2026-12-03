"""Resolve SAM3 weights from a local file or Hugging Face."""

import os
from pathlib import Path


def resolve_sam3_checkpoint(allow_download=True):
    explicit = os.environ.get("SAM3_CHECKPOINT")
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)
    if not allow_download:
        return None
    from huggingface_hub import hf_hub_download

    return hf_hub_download(os.environ.get("SAM3_REPO_ID", "facebook/sam3"), "sam3.pt")


def build_sam3_image_model_local(**kwargs):
    from sam3.model_builder import build_sam3_image_model

    kwargs.setdefault("checkpoint_path", resolve_sam3_checkpoint())
    return build_sam3_image_model(**kwargs)
