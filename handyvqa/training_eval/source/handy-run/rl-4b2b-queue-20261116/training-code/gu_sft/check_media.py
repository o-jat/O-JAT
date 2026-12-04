"""Decode every frame and compare video properties against the release manifest."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

from .prepare import read_jsonl, sha256


def main():
    import cv2
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    root, output = Path(args.dataset_root), Path(args.output)
    if output.exists():
        raise ValueError("Media report already exists")
    results = []
    for index, row in enumerate(read_jsonl(root / "media_manifest.jsonl"), 1):
        path = root / row["video_path"]
        if sha256(path) != row["video_sha256"]:
            raise ValueError(f"Video hash mismatch: {path}")
        expected = row["observed_video_metadata"]
        cap = cv2.VideoCapture(str(path))
        count = 0
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if abs(fps - float(Fraction(expected["avg_frame_rate"]))) > .01:
                raise ValueError(f"FPS mismatch: {path}")
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[:2] != (int(expected["height"]), int(expected["width"])):
                    raise ValueError(f"Frame dimensions mismatch: {path}")
                count += 1
        finally:
            cap.release()
        if count != int(expected["nb_frames"]):
            raise ValueError(f"Decoded {count}, expected {expected['nb_frames']} frames: {path}")
        results.append({"question_id": row["question_id"], "frames": count, "fps": fps})
        if index % 100 == 0:
            print(f"Decoded all frames of {index} videos", flush=True)
    result = {"verified_videos": len(results), "decoded_frames": sum(r["frames"] for r in results),
              "media_manifest_sha256": sha256(root / "media_manifest.jsonl"), "videos": results}
    with output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "videos"}))


if __name__ == "__main__":
    main()
