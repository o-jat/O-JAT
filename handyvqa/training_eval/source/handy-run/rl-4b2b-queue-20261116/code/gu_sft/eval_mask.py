"""Evaluation copy of native SAM3 crop, candidate filtering and mask ranking.
Native distillation files are read-only; provenance records their hashes.
"""
from __future__ import annotations
import json
import os
import re
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional, Dict
from .eval_mask_filtering import DEFAULT_FILTER, filter_candidates

class BBoxGeometry:
    BBOX_PROMPT_TEMPLATE = """Find a tight bounding box that encloses ALL visible instances of: "{object_desc}"

Rules:
- Include every single instance, even partially visible ones.
- Make the box containing all instances.
- Use NORMALIZED coordinates from 0 to 100, where (0, 0) is the top-left corner and (100, 100) is the bottom-right corner.
- Do NOT use absolute pixel coordinates.
- If no instance is visible, return null.

Return ONLY a JSON object with this exact schema, nothing else:
{{"x1": <int>, "y1": <int>, "x2": <int>, "y2": <int>}}

Where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."""


    def _parse_bbox(
        self,
        response: str,
        img_w: int,
        img_h: int,
        padding: float,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Extract (x1,y1,x2,y2) from the VLM response, map from normalized 0-100 coords 
        to absolute pixels, apply padding, and clip to image bounds.  Returns None if 
        the response contains "null" or cannot be parsed.
        """
        text = response.strip()

        # Model said there are no instances
        if re.search(r'\bnull\b', text, re.IGNORECASE):
            return None

        # Try to parse a JSON object with x1/y1/x2/y2 keys
        try:
            match = re.search(r'\{[^}]+\}', text, re.DOTALL)
            if match:
                data = json.loads(match.group())

                # Models vary in how they package the four numbers. Accept the
                # documented {"x1":..,"y1":..,"x2":..,"y2":..} as well as the
                # common variants where all four arrive in one list — e.g.
                # {"x1": [216, 300, 783, 716]} or {"bbox": [...]}, both observed
                # from Qwen3-VL. Without this the parse raises and the caller
                # silently falls back to the full image, quietly disabling the
                # bbox-cropped segmentation path.
                if not all(k in data for k in ("x1", "y1", "x2", "y2")):
                    flat = None
                    for v in data.values():
                        if isinstance(v, (list, tuple)) and len(v) == 4:
                            flat = v
                            break
                    if flat is None:
                        raise ValueError(f"unrecognised bbox payload: {data}")
                    data = dict(zip(("x1", "y1", "x2", "y2"), flat))
                elif isinstance(data.get("x1"), (list, tuple)) and len(data["x1"]) == 4:
                    data = dict(zip(("x1", "y1", "x2", "y2"), data["x1"]))

                raw = [float(data["x1"]), float(data["y1"]),
                       float(data["x2"]), float(data["y2"])]

                # The prompt asks for a normalized 0-100 grid, but not every
                # model obeys it — Qwen3-VL returns absolute pixels. Any value
                # above 100 cannot be a 0-100 coordinate, so treat the whole box
                # as pixels in that case. Without this the box is scaled by
                # img/100 a second time and comes out degenerate, and the caller
                # silently falls back to the full image.
                if max(raw) > 100.0:
                    x1, y1, x2, y2 = (int(v) for v in raw)
                else:
                    x1 = int(raw[0] * img_w / 100.0)
                    y1 = int(raw[1] * img_h / 100.0)
                    x2 = int(raw[2] * img_w / 100.0)
                    y2 = int(raw[3] * img_h / 100.0)

                # The model might accidentally swap corners – normalise
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)

                # Apply padding
                pad_x = int(padding * img_w)
                pad_y = int(padding * img_h)
                x1 = max(0,     x1 - pad_x)
                y1 = max(0,     y1 - pad_y)
                x2 = min(img_w, x2 + pad_x)
                y2 = min(img_h, y2 + pad_y)

                # Sanity: box must be non-degenerate and reasonably sized
                if x2 - x1 < 4 or y2 - y1 < 4:
                    print(f"  [bbox] Parsed box is degenerate ({x1},{y1},{x2},{y2}) – ignoring.")
                    return None

                return (x1, y1, x2, y2)
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            print(f"  [bbox] Could not parse bbox JSON ({exc}): {text[:120]}")

        return None


def _to_numpy_mask(mask_tensor) -> np.ndarray:
    """Convert a SAM3 mask tensor/array to a 2-D boolean numpy array."""
    m = mask_tensor
    if hasattr(m, 'cpu'):
        m = m.cpu().numpy()
    m = np.array(m)
    # Squeeze away leading channel dims (e.g. shape (1,H,W) → (H,W))
    while m.ndim > 2:
        m = m.squeeze(0)
    return m


class SAM3Segmenter:
    """Segment objects using SAM3 with text prompts."""
    
    # Alternative phrasings to try for common difficult objects
    PROMPT_VARIATIONS = {
        "gripper": ["robot gripper", "robotic arm", "metal gripper", "parallel gripper", "robot end effector"],
        "metallic": ["metal", "silver", "aluminum", "steel"],
        "robotic": ["robot", "mechanical", "automated"],
    }

    # Minimum fraction of total image pixels a valid instance mask must cover.
    # Masks smaller than this are assumed to be SAM noise / background bleed.
    MIN_MASK_AREA_FRAC: float = 0.0005

    def __init__(self, mask_filter_settings=None):
        self._model = None
        self._processor = None
        self.mask_filter_settings = {**DEFAULT_FILTER, **(mask_filter_settings or {})}
        self.last_candidates = None
    
    def _ensure_loaded(self):
        """Lazy load SAM3."""
        if self._model is not None:
            return
        
        print("\nLoading SAM3 model...")
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            
            checkpoint = os.environ.get("OVAD_SAM3_CHECKPOINT")
            self._model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=False) if checkpoint else build_sam3_image_model()
            self._processor = Sam3Processor(self._model)
            print("✓ SAM3 loaded successfully")
        except ImportError:
            raise RuntimeError(
                "SAM3 not installed. Install with:\n"
                "  git clone https://github.com/facebookresearch/sam3.git\n"
                "  cd sam3 && pip install -e .\n"
                "  huggingface-cli login"
            )
    
    def _generate_prompt_variations(self, prompt: str) -> List[str]:
        """Generate alternative phrasings for a prompt."""
        variations = [prompt]
        prompt_lower = prompt.lower()
        
        # Add variations based on keywords
        for keyword, alternatives in self.PROMPT_VARIATIONS.items():
            if keyword in prompt_lower:
                for alt in alternatives:
                    variations.append(prompt_lower.replace(keyword, alt))
        
        # Also try simpler versions
        words = prompt.split()
        if len(words) > 2:
            # Try last two words
            variations.append(" ".join(words[-2:]))
            # Try first two words  
            variations.append(" ".join(words[:2]))
        
        return list(dict.fromkeys(variations))  # Remove duplicates, preserve order

    # ------------------------------------------------------------------
    # Iterative instance discovery
    # ------------------------------------------------------------------

    def _apply_exclusion_mask(
        self,
        image: Image.Image,
        exclusion_mask: np.ndarray,
        fill_color: Tuple[int, int, int] = (128, 128, 128),
    ) -> Image.Image:
        """
        Return a copy of *image* with all pixels in *exclusion_mask* (bool or
        uint8>0) filled with *fill_color*.  SAM3 will therefore see the
        already-found instances as a neutral gray patch and segment the *next*
        distinct region instead.
        """
        img_arr = np.array(image).copy()
        binary = exclusion_mask > 0
        img_arr[binary] = fill_color
        return Image.fromarray(img_arr)

    def _set_image_from_array(self, image: Image.Image):
        """Re-initialise SAM3 processor state with a (possibly masked) image."""
        return self._processor.set_image(image)

    # ------------------------------------------------------------------
    # Crop / uncrop helpers for bbox-guided segmentation
    # ------------------------------------------------------------------

    @staticmethod
    def crop_image(
        image: Image.Image,
        bbox: Tuple[int, int, int, int],
    ) -> Image.Image:
        """Return the sub-image defined by *bbox* = (x1, y1, x2, y2)."""
        x1, y1, x2, y2 = bbox
        return image.crop((x1, y1, x2, y2))

    @staticmethod
    def uncrop_mask(
        crop_mask: np.ndarray,
        bbox: Tuple[int, int, int, int],
        full_h: int,
        full_w: int,
    ) -> np.ndarray:
        """
        Place *crop_mask* (H_crop × W_crop bool/uint8) back into a zero canvas
        of size (full_h × full_w) at the position described by *bbox*.

        This is a simple offset paste – no interpolation needed because the
        crop was taken without rescaling.
        """
        x1, y1, x2, y2 = bbox
        full_mask = np.zeros((full_h, full_w), dtype=crop_mask.dtype)
        # Clip destination region in case the crop was already clipped to
        # image bounds (should never differ, but defensive)
        dst_h = min(y2 - y1, full_h - y1)
        dst_w = min(x2 - x1, full_w - x1)
        full_mask[y1 : y1 + dst_h, x1 : x1 + dst_w] = \
            crop_mask[:dst_h, :dst_w]
        return full_mask

    def _all_masks_for_prompt(
        self,
        state,
        prompt: str,
        min_threshold: float,
        retry_with_variations: bool,
        total_pixels: int,
    ) -> List[Tuple[np.ndarray, float, str]]:
        """
        Query SAM3 with *prompt* (and optionally prompt variations) against an
        already-set image state and return ALL candidate masks that pass basic
        quality filters.

        Unlike the old _best_mask_for_prompt, this collects every mask whose
        score >= min_threshold and whose area >= MIN_MASK_AREA_FRAC, across all
        prompt variations.  Deduplication across variations is done by area-IoU
        so that the same physical region is not returned twice under two
        different phrasings.

        Returns
        -------
        List of (mask_2d, score, matched_prompt), sorted by score descending.
        """
        prompts_to_try = [prompt]
        if retry_with_variations:
            prompts_to_try = self._generate_prompt_variations(prompt)

        candidates: List[Tuple[np.ndarray, float, str]] = []

        for try_prompt in prompts_to_try:
            try:
                output = self._processor.set_text_prompt(state=state, prompt=try_prompt)
                masks  = output["masks"]
                scores = output["scores"]

                if hasattr(scores, "cpu"):
                    scores = scores.cpu().numpy()
                scores = np.array(scores)

                for i, score in enumerate(scores):
                    if float(score) < min_threshold:
                        continue

                    candidate = _to_numpy_mask(masks[i])
                    binary    = candidate > 0.5
                    area_frac = float(binary.sum()) / max(total_pixels, 1)

                    if area_frac < self.MIN_MASK_AREA_FRAC:
                        continue

                    # Deduplicate against masks already collected from other
                    # prompt variations (IoU > 0.7 means same region).
                    is_dup = False
                    for prev_mask, _, _ in candidates:
                        inter = np.logical_and(binary, prev_mask).sum()
                        union = np.logical_or(binary,  prev_mask).sum()
                        if inter / max(union, 1) > 0.7:
                            is_dup = True
                            break
                    if not is_dup:
                        candidates.append((binary, float(score), try_prompt))

            except Exception as e:
                if try_prompt == prompt:
                    print(f"    ✗ Error with prompt '{try_prompt}': {e}")

        # Sort best-score first so callers can iterate in confidence order.
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates

    def segment_instances(
        self,
        image_path: str,
        prompt: str,
        max_instances: int = 20,
        threshold: float = 0.3,
        min_threshold: float = 0.1,
        iou_threshold: float = 0.3,
        retry_with_variations: bool = True,
        crop_bbox: Optional[Tuple[int, int, int, int]] = None,
        max_iterations: int = 10,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        Find all instances of a single object class described by *prompt*.

        Strategy (new overlap-based approach)
        --------------------------------------
        Each iteration runs SAM3 on the ORIGINAL (unmodified) image so that
        previously found instances remain fully visible and can influence the
        model's attention.  All candidate masks returned by SAM3 in that
        iteration are collected and filtered against the already-accepted set
        using IoU:

          IoU <= iou_threshold  →  novel instance, accept it
          IoU >  iou_threshold  →  duplicate of a known instance, discard it

        This means a small amount of physical overlap between two real objects
        is allowed (they share a pixel border, say), while masks that are
        largely the same region as one already accepted are rejected.

        The loop runs for at most *max_iterations* iterations (hard cap = 10).
        It stops early as soon as the accepted count reaches *max_instances*.
        If an entire iteration yields zero new accepted masks the search has
        converged and exits immediately.

        Parameters
        ----------
        image_path        : path to the source image
        prompt            : text description of the object class
        max_instances     : target number of instances (early-stop threshold)
        threshold         : "good" confidence level, used only for log labels
        min_threshold     : candidates whose score < this are discarded
        iou_threshold     : max IoU a candidate may share with any accepted
                            mask and still be counted as a new instance
                            (default 0.3 – small overlap is fine)
        retry_with_variations : try alternate phrasings to widen the candidate pool
        crop_bbox         : optional (x1,y1,x2,y2) in full-image pixels; SAM3
                            operates on this crop and masks are unprojected back
        max_iterations    : hard cap on SAM3 call count (default 10)

        Returns
        -------
        (masks, scores) – masks are 2-D boolean np.ndarrays in FULL-IMAGE space.
        """
        self._ensure_loaded()

        full_image = Image.open(image_path).convert("RGB")
        full_H, full_W = np.array(full_image).shape[:2]

        # ---- Determine working image (cropped or full) ----------------------
        if crop_bbox is not None:
            x1c, y1c, x2c, y2c = crop_bbox
            base_image = self.crop_image(full_image, crop_bbox)
            print(f"  [crop] Operating on crop ({x1c},{y1c})→({x2c},{y2c})  "
                  f"[{x2c-x1c}×{y2c-y1c} px]")
        else:
            base_image = full_image

        H, W         = np.array(base_image).shape[:2]
        total_pixels = H * W

        accepted_masks:  List[np.ndarray] = []   # binary masks in CROP space
        accepted_scores: List[float]      = []

        print(f"\n  [iterative] Searching for instances of '{prompt}' "
              f"(max_instances={max_instances}, max_iter={max_iterations}, "
              f"iou_thresh={iou_threshold}, min_score={min_threshold})")

        # Set the image state ONCE – we never modify the image between iterations
        state = self._set_image_from_array(base_image)

        for iteration in range(max_iterations):
            # ---- Collect all candidate masks from SAM3 ----------------------
            candidates = self._all_masks_for_prompt(
                state=state,
                prompt=prompt,
                min_threshold=min_threshold,
                retry_with_variations=retry_with_variations,
                total_pixels=total_pixels,
            )

            if not candidates:
                print(f"    [iter {iteration+1}] No candidates above threshold – stopping.")
                break

            # ---- Filter candidates by IoU against accepted set --------------
            newly_accepted = 0
            for cand_mask, cand_score, matched_prompt in candidates:
                if len(accepted_masks) >= max_instances:
                    break

                # Compute max IoU of this candidate against every accepted mask
                max_iou = 0.0
                for prev in accepted_masks:
                    inter = np.logical_and(cand_mask, prev).sum()
                    union = np.logical_or(cand_mask,  prev).sum()
                    iou   = inter / max(union, 1)
                    if iou > max_iou:
                        max_iou = iou

                if max_iou > iou_threshold:
                    # Too much overlap with an already-accepted mask → duplicate
                    continue

                # Accept this candidate as a new instance
                conf_label   = "✓" if cand_score >= threshold else "⚠ (low conf)"
                matched_note = (f" [via '{matched_prompt}']"
                                if matched_prompt != prompt else "")
                print(f"    [iter {iteration+1}] #{len(accepted_masks)+1} "
                      f"{conf_label} score={cand_score:.3f}{matched_note} "
                      f"area={100*cand_mask.sum()/total_pixels:.2f}% "
                      f"max_iou_vs_accepted={max_iou:.2f}")

                accepted_masks.append(cand_mask)
                accepted_scores.append(cand_score)
                newly_accepted += 1

            print(f"    [iter {iteration+1}] +{newly_accepted} new  "
                  f"total={len(accepted_masks)}/{max_instances}")

            # Early-stop: target reached
            if len(accepted_masks) >= max_instances:
                print(f"  [iterative] Reached max_instances={max_instances} – stopping early.")
                break

            # Early-stop: iteration added nothing new (converged)
            if newly_accepted == 0:
                print(f"  [iterative] No new instances in iter {iteration+1} – converged.")
                break

        print(f"  [iterative] Found {len(accepted_masks)} instance(s) of '{prompt}'")

        # ---- Unproject masks back to full-image space -----------------------
        if crop_bbox is not None:
            found_masks_full = [
                self.uncrop_mask(m, crop_bbox, full_H, full_W)
                for m in accepted_masks
            ]
        else:
            found_masks_full = accepted_masks

        return found_masks_full, accepted_scores

    # ------------------------------------------------------------------
    # Original single-instance segment() kept intact for backward compat
    # ------------------------------------------------------------------

    def segment(
        self, 
        image_path: str, 
        object_prompts: List[str],
        threshold: float = 0.3,
        retry_with_variations: bool = True,
        min_threshold: float = 0.1,
        max_instances: int = 1,
        iou_threshold: float = 0.3,
        crop_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Segment objects using text prompts.

        When *max_instances* > 1 the overlap-based iterative loop is used for
        every prompt, discovering all distinct instances of the same object
        class.  SAM3 always sees the unmodified image; new candidates are
        accepted when their IoU with every already-accepted mask is <=
        *iou_threshold*.

        When *crop_bbox* is provided (x1,y1,x2,y2 in full-image pixels), SAM3
        operates on that crop region only.  All returned masks are in
        full-image coordinates regardless.
        
        Args:
            image_path        : Path to image
            object_prompts    : List of object descriptions
            threshold         : Confidence threshold for "high confidence" label
            retry_with_variations : Try alternative phrasings if initial fails
            min_threshold     : Discard candidates with score below this
            max_instances     : Target number of instances per prompt
            iou_threshold     : Max IoU a candidate may share with any accepted
                                mask and still count as a new instance (default
                                0.3).  Raise to allow more overlap; lower to be
                                stricter about duplicates.
            crop_bbox         : Optional (x1,y1,x2,y2) crop region.
        
        Returns:
            (mask_array, metadata_dict)  –  mask_array is always full-image size.
        """
        self._ensure_loaded()
        
        image = Image.open(image_path).convert("RGB")
        H, W = np.array(image).shape[:2]
        
        candidate_masks = []
        obj_id = 1
        segmented_objects = []
        failed_objects = []
        
        for prompt in object_prompts:
            print(f"  Segmenting: '{prompt}'...")

            if max_instances > 1:
                # ---- Multi-instance path ------------------------------------
                masks, scores = self.segment_instances(
                    image_path=image_path,
                    prompt=prompt,
                    max_instances=max_instances,
                    threshold=threshold,
                    min_threshold=min_threshold,
                    iou_threshold=iou_threshold,
                    retry_with_variations=retry_with_variations,
                    crop_bbox=crop_bbox,
                )

                if not masks:
                    failed_objects.append({"prompt": prompt, "best_score": 0.0})
                    print(f"    ✗ No instances found for '{prompt}'")
                    continue

                for inst_mask, inst_score in zip(masks, scores):
                    candidate_masks.append(np.asarray(inst_mask, dtype=bool))
                    low_conf = inst_score < threshold
                    segmented_objects.append({
                        "id":             obj_id,
                        "prompt":         prompt,
                        "matched_prompt": prompt,
                        "score":          inst_score,
                        "pixels":         int(inst_mask.sum()),
                        "low_confidence": low_conf,
                    })
                    obj_id += 1

            else:
                # ---- Original single-instance path --------------------------
                # Apply crop if requested
                if crop_bbox is not None:
                    work_image  = self.crop_image(image, crop_bbox)
                    cx1, cy1, cx2, cy2 = crop_bbox
                else:
                    work_image  = image

                state = self._processor.set_image(work_image)
                found      = False
                best_mask  = None
                best_score = 0.0
                best_prompt = prompt

                prompts_to_try = [prompt]
                if retry_with_variations:
                    prompts_to_try = self._generate_prompt_variations(prompt)

                for try_prompt in prompts_to_try:
                    if found:
                        break
                        
                    try:
                        output = self._processor.set_text_prompt(state=state, prompt=try_prompt)
                        
                        masks_out  = output["masks"]
                        scores_out = output["scores"]
                        
                        if hasattr(scores_out, 'cpu'):
                            scores_out = scores_out.cpu().numpy()
                        
                        for i, score in enumerate(scores_out):
                            if score >= threshold:
                                mask = _to_numpy_mask(masks_out[i])
                                if score > best_score:
                                    best_mask   = mask
                                    best_score  = float(score)
                                    best_prompt = try_prompt
                                    found = True
                            elif score >= min_threshold and score > best_score:
                                mask = _to_numpy_mask(masks_out[i])
                                best_mask   = mask
                                best_score  = float(score)
                                best_prompt = try_prompt
                                
                    except Exception as e:
                        if try_prompt == prompt:
                            print(f"    ✗ Error: {e}")

                if found or (best_mask is not None and best_score >= min_threshold):
                    # Unproject mask to full-image space if we used a crop
                    if crop_bbox is not None:
                        best_mask = self.uncrop_mask(
                            best_mask > 0.5, crop_bbox, H, W
                        ).astype(best_mask.dtype)

                    if found:
                        candidate_masks.append(best_mask > 0.5)
                        segmented_objects.append({
                            "id":             obj_id,
                            "prompt":         prompt,
                            "matched_prompt": best_prompt,
                            "score":          best_score,
                            "pixels":         int(np.sum(best_mask > 0.5))
                        })
                        if best_prompt != prompt:
                            print(f"    ✓ Found with '{best_prompt}' (score: {best_score:.3f}) -> Object ID {obj_id}")
                        else:
                            print(f"    ✓ Found (score: {best_score:.3f}) -> Object ID {obj_id}")
                        obj_id += 1
                    else:
                        candidate_masks.append(best_mask > 0.5)
                        segmented_objects.append({
                            "id":             obj_id,
                            "prompt":         prompt,
                            "matched_prompt": best_prompt,
                            "score":          best_score,
                            "pixels":         int(np.sum(best_mask > 0.5)),
                            "low_confidence": True
                        })
                        print(f"    ⚠ Found with LOW confidence (score: {best_score:.3f}) -> Object ID {obj_id}")
                        obj_id += 1
                else:
                    failed_objects.append({"prompt": prompt, "best_score": best_score})
                    print(f"    ✗ Not found (best score: {best_score:.3f})")
        
        # Keep pre-raster candidates for controlled ablations and provenance.
        # Prompts and SAM3 candidate generation above remain unchanged.
        self.last_candidates = (candidate_masks, segmented_objects)
        combined_mask, metadata = filter_candidates(
            candidate_masks, segmented_objects, (H, W), **self.mask_filter_settings)
        metadata["failed"] = failed_objects
        print(f"  [mask filter] {len(candidate_masks)} candidates -> "
              f"{metadata['total_objects']} visible instances")
        
        return combined_mask, metadata


def scan_frames_for_objects(
    input_processor: InputProcessor,
    object_prompts: List[str],
    segmenter: SAM3Segmenter,
    detector: "VLMObjectDetector",
    num_frames_to_scan: int = 5,
    threshold: float = 0.3,
    max_instances: int = 8,
    iou_threshold: float = 0.5,
    bbox_padding: float = 0.1,
    bbox_object_desc: Optional[str] = None,
    prefer_prompt_coverage: bool = False,
    additional_frames_on_missing: int = 0,
) -> Tuple[int, np.ndarray, Dict]:
    """
    Scan multiple frames to find the best result.

    For each sampled frame the function:
      1. Calls the VLM to obtain a tight bounding box that encloses all
         instances of the target object class in *that specific frame*.
      2. Crops the frame to that box (with padding) and runs SAM3 on the crop.
      3. Unprojects the resulting masks back to full-image coordinates.

    The best frame is chosen as the one whose accepted masks cover the largest
    total pixel area in the full image. With prefer_prompt_coverage, the number
    of distinct retained target prompts takes priority over area.

    Args:
        input_processor   : The input processor with extracted frames.
        object_prompts    : List of object descriptions to segment.
        segmenter         : SAM3 segmenter instance.
        detector          : VLMObjectDetector used for per-frame bbox calls.
        num_frames_to_scan: Number of frames to sample evenly across the clip.
        threshold         : SAM3 confidence threshold.
        max_instances     : Max instances per prompt.
        iou_threshold     : IoU threshold for duplicate filtering.
        bbox_padding      : Padding fraction added around the VLM bbox crop.
        bbox_object_desc  : Object description forwarded to locate_group_bbox.
                            Defaults to the first element of object_prompts.

    Returns:
        (best_frame_index, mask, metadata)
        mask is in full-image coordinates; metadata includes per-object info
        plus a "crop_bbox" key showing the VLM bbox used for that frame.
    """
    if type(num_frames_to_scan) is not int or num_frames_to_scan < 1:
        raise ValueError("num_frames_to_scan must be a positive integer")
    if type(additional_frames_on_missing) is not int or additional_frames_on_missing < 0:
        raise ValueError("additional_frames_on_missing must be a nonnegative integer")
    # Fall back to the first prompt as the bbox query description
    if bbox_object_desc is None:
        bbox_object_desc = object_prompts[0]

    if input_processor.num_frames <= 1:
        # Single-frame input: run bbox + SAM on that one frame
        frame_path = (input_processor.get_frame_path(0)
                      or str(input_processor.selected_frame_path))
        crop_bbox = detector.locate_group_bbox(
            frame_path,
            object_desc=bbox_object_desc,
            padding=bbox_padding,
        )
        mask, metadata = segmenter.segment(
            frame_path, object_prompts, threshold,
            max_instances=max_instances,
            iou_threshold=iou_threshold,
            crop_bbox=crop_bbox,
        )
        metadata["crop_bbox"] = crop_bbox
        found = sorted({item["prompt"] for item in metadata.get("objects", [])})
        metadata["scan_audit"] = [{"round": 0, "frame_idx": 0, "found_entities": found,
                                   "mask_area": int((mask > 0).sum())}]
        metadata["scan_frame_indices"] = [0]
        metadata["unresolved_entities"] = sorted(set(object_prompts) - set(found))
        return 0, mask, metadata

    # Sample frames evenly across the video
    frame_indices = []
    step = max(1, input_processor.num_frames // num_frames_to_scan)
    for i in range(0, input_processor.num_frames, step):
        frame_indices.append(i)
        if len(frame_indices) >= num_frames_to_scan:
            break

    print(f"\nScanning {len(frame_indices)} frames "
          f"(per-frame VLM bbox + SAM3)...")
    print(f"  Frame indices: {frame_indices}")

    best_frame_idx  = 0
    best_mask       = None
    best_metadata   = None
    best_total_area = -1
    best_score = None
    initial_count = len(frame_indices)
    scan_audit = []

    # Extend the list only after the initial round finishes.
    for position, frame_idx in enumerate(frame_indices):
        frame_path = input_processor.get_frame_path(frame_idx)
        if frame_path is None:
            raise ValueError(f"Missing scan frame: {frame_idx}")

        print(f"\n  Frame {frame_idx}:")

        # Step 1: Ask the VLM for a bbox on THIS frame
        crop_bbox = detector.locate_group_bbox(
            frame_path,
            object_desc=bbox_object_desc,
            padding=bbox_padding,
        )

        # Step 2: Run SAM3 on the (possibly cropped) frame
        mask, metadata = segmenter.segment(
            frame_path,
            object_prompts,
            threshold,
            retry_with_variations=True,
            min_threshold=0.1,
            max_instances=max_instances,
            iou_threshold=iou_threshold,
            crop_bbox=crop_bbox,
        )
        metadata["crop_bbox"] = crop_bbox

        # Step 3: Score = total accepted mask area in full-image pixels
        if prefer_prompt_coverage and crop_bbox and not np.any(mask > 0):
            # The crop can exclude useful context. Never substitute a synthetic mask.
            cropped_metadata = metadata
            mask, metadata = segmenter.segment(
                frame_path, object_prompts, threshold,
                retry_with_variations=True, min_threshold=0.1,
                max_instances=max_instances, iou_threshold=iou_threshold, crop_bbox=None)
            metadata["crop_bbox"] = None
            metadata["crop_fallback"] = {"reason": "empty_crop_segmentation",
                                         "original_crop_bbox": crop_bbox,
                                         "original_result": cropped_metadata}
        total_area = int((mask > 0).sum())
        num_found  = metadata["total_objects"]
        print(f"    Found {num_found} instance(s), "
              f"total_mask_area={total_area} px  "
              f"crop={'yes' if crop_bbox else 'full image'}")

        found = sorted({item["prompt"] for item in metadata.get("objects", [])})
        coverage = len(found)
        scan_audit.append({"round": int(position >= initial_count), "frame_idx": frame_idx,
                           "found_entities": found, "mask_area": total_area,
                           "crop_bbox": metadata.get("crop_bbox"),
                           "full_image_fallback": "crop_fallback" in metadata})
        score = (coverage, total_area) if prefer_prompt_coverage else (total_area,)
        if best_score is None or score > best_score:
            best_score = score
            best_total_area = total_area
            best_frame_idx  = frame_idx
            best_mask       = mask
            best_metadata   = metadata

        if position == initial_count - 1 and additional_frames_on_missing:
            best_found = {item["prompt"] for item in best_metadata.get("objects", [])}
            if best_total_area == 0 or set(object_prompts) - best_found:
                remaining = sorted(set(range(input_processor.num_frames)) - set(frame_indices))
                count = min(additional_frames_on_missing, len(remaining))
                extra = [remaining[int((i + 0.5) * len(remaining) / count)] for i in range(count)]
                frame_indices.extend(extra)
                print(f"  [Scan fallback] Additional frames: {extra}")

    best_metadata = dict(best_metadata or {})
    best_metadata["scan_audit"] = scan_audit
    best_metadata["scan_frame_indices"] = [item["frame_idx"] for item in scan_audit]
    best_metadata["unresolved_entities"] = sorted(
        set(object_prompts) - {item["prompt"] for item in best_metadata.get("objects", [])})

    print(f"\n  Best frame: {best_frame_idx} "
          f"(total_mask_area={best_total_area} px)")
    return best_frame_idx, best_mask, best_metadata


