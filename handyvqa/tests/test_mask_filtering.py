"""Behavioral checks for overlapping masks, provenance and native integration."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from annotate.mask_filtering import filter_candidates
from annotate.vlm_mask_grounded import SAM3Segmenter


def rectangle(y1, x1, y2, x2, shape=(40, 40)):
    mask = np.zeros(shape, dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


def records(*entries):
    return [{"id": i + 1, "prompt": prompt, "score": score} for i, (prompt, score) in enumerate(entries)]


class MaskFilteringTests(unittest.TestCase):
    def run_filter(self, masks, entries, **kwargs):
        options = dict(cross_prompt_iou=.8, min_area_pixels=0, min_area_fraction=0)
        options.update(kwargs)
        return filter_candidates(masks, entries, (40, 40), **options)

    def test_cross_prompt_duplicate_keeps_higher_score_and_provenance(self):
        masks = [rectangle(2, 2, 20, 20), rectangle(2, 3, 20, 21)]
        entries = records(("playing card", .7), ("hand holding card", .9))
        image, metadata = self.run_filter(masks, entries)
        self.assertEqual(set(np.unique(image)), {0, 2})
        removed = metadata["filtering"]["candidates"][0]
        self.assertEqual(removed["reason"], "cross_prompt_duplicate")
        self.assertEqual(removed["duplicate_of"], 2)
        self.assertGreater(removed["duplicate_iou"], .8)
        self.assertNotIn("status", entries[0])

    def test_containment_does_not_remove_small_object_inside_large_object(self):
        masks = [rectangle(1, 1, 35, 35), rectangle(10, 10, 20, 20)]
        image, meta = self.run_filter(masks, records(("hand", .95), ("card", .9)))
        self.assertEqual(meta["total_objects"], 2)
        self.assertEqual(set(np.unique(image)), {0, 1, 2})

    def test_distinct_same_class_instances_survive(self):
        masks = [rectangle(1, 1, 10, 10), rectangle(20, 20, 30, 30)]
        _, meta = self.run_filter(masks, records(("card", .9), ("playing card", .8)))
        self.assertEqual(meta["total_objects"], 2)

    def test_same_prompt_is_left_to_upstream_instance_dedup(self):
        masks = [rectangle(2, 2, 20, 20), rectangle(2, 3, 20, 21)]
        _, meta = self.run_filter(masks, records(("card", .8), ("card", .9)))
        self.assertEqual(meta["total_objects"], 2)

    def test_area_checks_remaining_pixels_after_overwrite(self):
        masks = [rectangle(2, 2, 20, 20), rectangle(2, 3, 20, 21)]
        image, meta = self.run_filter(masks, records(("card", .9), ("hand", .8)),
                                      cross_prompt_iou=None, min_area_pixels=20)
        self.assertEqual(set(np.unique(image)), {0, 2})
        first = meta["filtering"]["candidates"][0]
        self.assertEqual(first["reason"], "area_after_composition")
        self.assertEqual(first["residual_pixels"], 18)

    def test_absolute_and_fractional_thresholds_and_boundary(self):
        masks = [rectangle(0, 0, 2, 5), rectangle(3, 0, 5, 4), rectangle(6, 0, 7, 1)]
        _, meta = self.run_filter(masks, records(("a", .9), ("b", .8), ("c", .7)),
                                 min_area_pixels=5, min_area_fraction=10 / 1600)
        self.assertEqual([o["id"] for o in meta["objects"]], [1])
        self.assertEqual(meta["filtering"]["settings"]["effective_min_area"], 10)

    def test_disabled_filters_reproduce_legacy_label_painting(self):
        masks = [rectangle(1, 1, 20, 20), rectangle(1, 2, 20, 21)]
        expected = np.zeros((40, 40), dtype=np.uint8)
        for i, mask in enumerate(masks, 1):
            expected[mask] = i
        actual, _ = self.run_filter(masks, records(("a", .8), ("b", .9)), cross_prompt_iou=None)
        np.testing.assert_array_equal(actual, expected)

    def test_empty_input_and_empty_masks_do_not_create_objects(self):
        for masks, entries in (([], []), ([np.zeros((40, 40), dtype=bool)], records(("x", .9)))):
            actual, meta = self.run_filter(masks, entries)
            self.assertFalse(actual.any())
            self.assertEqual(meta["total_objects"], 0)

    def test_metadata_matches_actual_pixels_after_composition(self):
        masks = [rectangle(1, 1, 30, 30), rectangle(15, 15, 35, 35)]
        image, meta = self.run_filter(masks, records(("a", .9), ("b", .8)))
        for item in meta["objects"]:
            self.assertEqual(item["pixels"], int((image == item["id"]).sum()))
            self.assertEqual(item["raw_pixels"], int(masks[item["id"] - 1].sum()))

    def test_invalid_thresholds_ids_and_shapes_are_rejected(self):
        for settings in ({"min_area_pixels": -1}, {"min_area_fraction": float("nan")},
                         {"cross_prompt_iou": 0}, {"cross_prompt_iou": 1.1}):
            with self.assertRaises(ValueError):
                self.run_filter([], [], **settings)
        with self.assertRaises(ValueError):
            self.run_filter([rectangle(1, 1, 5, 5)], [{"id": 255, "prompt": "x", "score": .9}])
        with self.assertRaises(ValueError):
            self.run_filter([np.zeros((5, 5))], records(("x", .9)))

    def test_native_segment_filters_across_separate_prompt_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "frame.png"
            Image.new("RGB", (40, 40)).save(image)
            model = SAM3Segmenter({"min_area_pixels": 0, "min_area_fraction": 0})
            masks = [rectangle(2, 2, 20, 20), rectangle(2, 3, 20, 21)]
            with patch.object(model, "_ensure_loaded"), patch.object(
                    model, "segment_instances", side_effect=[([masks[0]], [.7]), ([masks[1]], [.9])]) as calls:
                output, meta = model.segment(str(image), ["card", "playing card"], max_instances=8)
            self.assertEqual([c.kwargs["prompt"] for c in calls.call_args_list], ["card", "playing card"])
            self.assertEqual(meta["total_objects"], 1)
            self.assertEqual(set(np.unique(output)), {0, 2})
            self.assertEqual(len(model.last_candidates[0]), 2)


if __name__ == "__main__":
    unittest.main()
