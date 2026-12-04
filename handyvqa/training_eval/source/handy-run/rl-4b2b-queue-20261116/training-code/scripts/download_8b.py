"""Download and verify the pinned SFT checkpoint; never launches training."""
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


REPO = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"


def main():
    root = Path(os.environ.get("GU_SFT_STORAGE", "/scratch/ziyir2/GU_SFT")) / "models"
    target = root / "Qwen3-VL-8B-Instruct"
    staging = root / ".Qwen3-VL-8B-Instruct.download"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    files = {item.rfilename: item for item in info.siblings
             if item.rfilename.endswith((".json", ".safetensors", ".txt"))}
    print(f"Downloading {REPO}@{REVISION}: {len(files)} files", flush=True)
    snapshot_download(REPO, revision=REVISION, local_dir=staging,
                      allow_patterns=list(files), max_workers=4)
    verified = {}
    for name, item in sorted(files.items()):
        path = staging / name
        if path.stat().st_size != item.size:
            raise ValueError(f"File size mismatch: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        checksum = digest.hexdigest()
        if item.lfs and checksum != item.lfs.sha256:
            raise ValueError(f"SHA256 mismatch: {name}")
        verified[name] = {"bytes": item.size, "sha256": checksum,
                          "matches_hub_lfs_sha256": bool(item.lfs)}
        print(f"Verified {name}: {item.size:,} bytes", flush=True)
    index = json.loads((staging / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"].values()) <= set(verified)
    manifest = dict(repo_id=REPO, revision=REVISION, files=verified,
                    total_bytes=sum(v["bytes"] for v in verified.values()))
    (staging / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    staging.rename(target)
    print(f"Complete: {target}", flush=True)


if __name__ == "__main__":
    main()
