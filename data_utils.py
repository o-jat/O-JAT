import re
from pathlib import Path


def video_key(path: str) -> str:
    p = str(path).replace("\\", "/")
    for anchor in ("/Phys-AD/", "/PhysAD/", "/physad_frames/Phys-AD/"):
        if anchor in p:
            p = p.split(anchor, 1)[1]
            break
    else:
        p = Path(p).name
    p = re.sub("\\.(mp4|avi|mov|mkv)$", "", p, flags=re.IGNORECASE)
    return p.strip("/").replace("/", "_")


def read_jsonl(path):
    import json

    with open(path) as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
