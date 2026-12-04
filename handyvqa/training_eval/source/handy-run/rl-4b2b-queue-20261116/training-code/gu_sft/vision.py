"""VAD-compatible visual preprocessing and current-assistant loss masking."""
import math
from pathlib import Path
from collections import OrderedDict

VISION_DEFAULTS = dict(vision_preprocessing="vad", sample_interval=10, max_image_size=512,
                       sample_fps=2.0, max_frames=16, min_pixels=4096,
                       max_pixels=262144, directory_fps=None)


def processor_image_kwargs(settings):
    if settings["vision_preprocessing"] == "vad":
        # Qwen3-VL-8B-Instruct defaults used by the reference AutoProcessor.
        return dict(min_pixels=65536, max_pixels=16777216)
    return {key: settings[key] for key in ("min_pixels", "max_pixels")}


def make_frame_loader(settings, cache_size=2):
    return FrameLoader(settings["sample_fps"], settings["max_frames"], settings["max_pixels"],
                       cache_size, settings["directory_fps"],
                       mode=settings["vision_preprocessing"], sample_interval=settings["sample_interval"],
                       max_image_size=settings["max_image_size"])

def frame_indices(count, source_fps, sample_fps, max_frames):
    if count < 1 or not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Cannot sample input with unknown frame count or FPS")
    # Include both endpoints. Cap before constructing indices for long videos.
    wanted = min(count, max_frames, max(2, math.ceil((count - 1) / source_fps * sample_fps) + 1))
    if wanted == 1:
        return [0]
    return sorted({round(i * (count - 1) / (wanted - 1)) for i in range(wanted)})


class FrameLoader:
    def __init__(self, fps=2.0, max_frames=16, max_pixels=262144, cache_size=2, directory_fps=None,
                 *, mode="vad", sample_interval=10, max_image_size=512):
        if mode not in ("vad", "uniform") or sample_interval < 1 or max_image_size < 1:
            raise ValueError("Invalid visual preprocessing mode, sample interval or image size")
        self.mode, self.sample_interval, self.max_image_size = mode, sample_interval, max_image_size
        self.fps, self.max_frames, self.max_pixels = fps, max_frames, max_pixels
        self.cache_size, self.directory_fps = cache_size, directory_fps
        self.cache = OrderedDict()

    def __call__(self, filename):
        from PIL import Image
        if filename in self.cache:
            self.cache.move_to_end(filename)
            return self.cache[filename]
        path = Path(filename)
        frames = []

        def vad_image(frame):
            from qwen_vl_utils import fetch_image
            image = Image.fromarray(frame)
            image.thumbnail((self.max_image_size, self.max_image_size), Image.Resampling.LANCZOS)
            # Match process_vision_info's image branch, including its default
            # image_patch_size=14. Do not replace this with a different resize.
            return fetch_image({"image": image})

        def bounded(image):
            image = image.convert("RGB")
            scale = min(1.0, math.sqrt(self.max_pixels / (image.width * image.height)))
            if scale < 1:
                image = image.resize((max(1, int(image.width * scale)),
                                      max(1, int(image.height * scale))), Image.Resampling.LANCZOS)
            return image

        if self.mode == "vad":
            import cv2
            if path.is_dir():
                # The reference uses lexicographic ordering and OpenCV decoding.
                files = sorted(p for p in path.iterdir() if p.suffix in
                               {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP"})
                for image_path in files[::self.sample_interval]:
                    frame = cv2.imread(str(image_path))
                    if frame is None:
                        raise ValueError(f"Cannot decode image: {image_path}")
                    frames.append(vad_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            else:
                cap = cv2.VideoCapture(str(path))
                try:
                    if not cap.isOpened():
                        raise ValueError(f"Cannot open video: {path}")
                    index = 0
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        if index % self.sample_interval == 0:
                            frames.append(vad_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                        index += 1
                finally:
                    cap.release()
            if not frames:
                raise ValueError(f"No decodable frames: {path}")
        elif path.is_dir():
            import re
            if not self.directory_fps:
                raise ValueError("Frame directories require --directory-fps")
            files = sorted((p for p in path.iterdir() if p.suffix.lower() in
                            {".jpg", ".jpeg", ".png", ".bmp"}),
                           key=lambda p: [int(s) if s.isdigit() else s.lower()
                                          for s in re.split(r"(\d+)", p.name)])
            indices = frame_indices(len(files), self.directory_fps, self.fps, self.max_frames)
            for index in indices:
                with Image.open(files[index]) as image:
                    frames.append(bounded(image))
        else:
            import cv2
            cap = cv2.VideoCapture(str(path))
            try:
                if not cap.isOpened():
                    raise ValueError(f"Cannot open video: {path}")
                indices = frame_indices(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                                        cap.get(cv2.CAP_PROP_FPS), self.fps, self.max_frames)
                for index in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Cannot decode frame {index}: {path}")
                    frames.append(bounded(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
            finally:
                cap.release()
        if self.cache_size:
            self.cache[filename] = frames
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return frames


def messages_for(row, frames):
    messages = [{"role": "system", "content": [{"type": "text", "text": row["system"]}]},
                {"role": "user", "content": [{"type": "image", "image": frame} for frame in frames]
                 + [{"type": "text", "text": row["instruction"]}]}]
    for assistant, observation in row["history"]:
        messages.extend([{"role": "assistant", "content": [{"type": "text", "text": assistant}]},
                         {"role": "user", "content": [{"type": "text", "text": observation}]}])
    return messages


def output_labels(full, prefix):
    """Use attention masks, not pad token IDs: EOS can share the pad ID."""
    import torch
    labels = torch.full_like(full["input_ids"], -100)
    for i in range(len(labels)):
        positions = full["attention_mask"][i].bool().nonzero(as_tuple=True)[0]
        full_ids = full["input_ids"][i, positions]
        prefix_ids = prefix["input_ids"][i, prefix["attention_mask"][i].bool()]
        size = len(prefix_ids)
        if size >= len(full_ids) or not torch.equal(full_ids[:size], prefix_ids):
            raise ValueError("Chat template prefix mismatch or empty target; refusing incorrect loss masking")
        labels[i, positions[size:]] = full_ids[size:]
    return labels


class HandyVQACollator:
    def __init__(self, processor, loader, max_length=0):
        self.processor, self.loader, self.max_length = processor, loader, max_length

    def __call__(self, features):
        full_texts, prefix_texts, images = [], [], []
        for row in features:
            frames = self.loader(row["input"])
            if not frames:
                raise ValueError(f"No images for {row['_source']}")
            messages = messages_for(row, frames)
            # End the masked prefix before the assistant header, as in VAD.
            # Attention-mask-based alignment still protects real EOS tokens.
            prefix_texts.append(self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False))
            messages = messages + [{"role": "assistant", "content": [{"type": "text", "text": row["output"]}]}]
            full_texts.append(self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False))
            images.extend(frames)
        # Images are decoded once; the two processor calls must expand the same
        # image tokens to determine the exact answer boundary for each sample.
        full = self.processor(text=full_texts, images=images, padding=True,
                              truncation=False, return_tensors="pt")
        lengths = full["attention_mask"].sum(dim=1).tolist()
        for row, length in zip(features, lengths):
            if self.max_length and length > self.max_length:
                raise ValueError(f"{row['_source']}: {length} tokens > {self.max_length}; "
                                 "adjust visual preprocessing or use shorter evidence")
        prefix = self.processor(text=prefix_texts, images=images, padding=True,
                                truncation=False, return_tensors="pt")
        full["labels"] = output_labels(full, prefix)
        return full


