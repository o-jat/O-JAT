"""Local checks for target selection and instance-focused requests; no teacher calls."""
import copy
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import pipeline
from annotate import vlm_mask_grounded as masks
from task_prompts import tracking_prompts
from task_resume import resolve_run
from task_runtime import parse_worker_response
from TubeletGraph.vlm import prompt_vlm


class RelevantSegmentationTests(unittest.TestCase):
    def run_segment(self, entities, scan=False):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            frame = root / "frame.jpg"
            frame.write_bytes(b"mock image")
            calls = []
            detector = types.SimpleNamespace(locate_group_bbox=Mock(return_value=None))
            raw = np.zeros((20, 20), dtype=np.uint8)
            raw[2:10, 2:10] = 1

            def segment(path, objects, **kwargs):
                calls.append(("segment", objects))
                self.assertEqual(objects, ["right hand", "pencil"])
                self.assertIsNone(kwargs.get("crop_bbox"))
                return raw, {"total_objects": 1, "objects": [{"id": 1, "prompt": "right hand"}]}

            segmenter = types.SimpleNamespace(segment=segment)
            def scan_targets(processor, objects, selected_segmenter, **kwargs):
                self.assertEqual(calls[0][0], "select")
                self.assertTrue(kwargs["prefer_prompt_coverage"])
                self.assertIn("right hand", kwargs["bbox_object_desc"])
                self.assertIn("pencil", kwargs["bbox_object_desc"])
                output, metadata = selected_segmenter.segment(str(frame), objects)
                return 1, output, metadata

            module = types.SimpleNamespace(
                InputProcessor=lambda *a, **k: types.SimpleNamespace(
                    process=lambda: (str(frame), None), num_frames=2 if scan else 1),
                VLMObjectDetector=lambda *a, **k: detector,
                scan_frames_for_objects=scan_targets,
                save_vos_mask=Mock())
            native = object.__new__(pipeline.OVADPipeline)
            native.verbose = False
            native.endpoint = (None, "mock")
            native.use_best_frame = True
            native.adapter = types.SimpleNamespace(
                tmp_prefix="test_relevant_", unique_stem=lambda p: "sample",
                mask_dir=lambda *a: root / "mask", bbox_object_desc=None,
                bbox_padding=None, max_instances=8, narrate_style="generic",
                grounding_objects=lambda *a: ["right hand", "pencil", "bottle"],
                narrate_objects=lambda objects: objects)
            native._load_segment_module = lambda: module
            native._get_segmenter = lambda: segmenter
            native._materialise_frames = lambda *a: [0]
            native._save_bbox_visualisation = Mock()

            def select(frames, objects, narrate):
                calls.append(("select", list(objects)))
                self.assertEqual(narrate, "A hand holds a pencil.")
                return entities

            # Use task-owned temporary paths so successful native scratch does not persist.
            with patch.object(pipeline.tempfile, "mkdtemp", side_effect=[str(root / "scratch"), str(root / "extract")]), \
                    patch.object(pipeline, "generate_narrate_and_fps", return_value=("A hand holds a pencil.", 4)):
                result = native.segment_object_grounding("sample.mp4", {}, grounding_selector=select)
            if not entities:
                self.assertFalse(result[2])
                self.assertEqual([c[0] for c in calls], ["select"])
                self.assertFalse((root / "mask/obj.json").exists())
                return
            self.assertTrue(result[2])
            self.assertEqual([c[0] for c in calls], ["select", "segment"])
            self.assertEqual(json.loads((root / "mask/obj.json").read_text()),
                             ["right hand", "pencil", "bottle"])
            metadata = json.loads((root / "mask/segmentation_metadata.json").read_text())
            self.assertEqual(metadata["tracking_targets"], [{"mask_id": 1, "entity": "right hand"}])
            self.assertEqual(metadata["unresolved_entities"], ["pencil"])
            if scan:
                self.assertEqual(result[-1], 1)
            else:
                bbox_description = detector.locate_group_bbox.call_args.kwargs["object_desc"]
                self.assertIn("right hand", bbox_description)
                self.assertIn("pencil", bbox_description)
                self.assertNotIn("bottle", bbox_description)

    def test_only_related_entities_segmented_recognition_and_missing_targets_preserved(self):
        self.run_segment(["right hand", "pencil", "right hand"])

    def test_empty_selection_does_not_fall_back_to_all_objects(self):
        self.run_segment([])

    def test_multi_frame_native_path_receives_selected_targets_and_coverage_policy(self):
        self.run_segment(["right hand", "pencil"], scan=True)

    def test_scan_prefers_entity_coverage_only_when_enabled(self):
        processor = types.SimpleNamespace(num_frames=2, get_frame_path=lambda i: f"frame_{i}.jpg")
        large = np.ones((10, 10), dtype=np.uint8)
        small = np.zeros((10, 10), dtype=np.uint8)
        small[:2] = 1
        small[2:4] = 2
        detector = types.SimpleNamespace(locate_group_bbox=Mock(return_value=None))
        for enabled, expected in [(False, 0), (True, 1)]:
            segmenter = types.SimpleNamespace(segment=Mock(side_effect=[
                (large, {"total_objects": 1, "objects": [{"prompt": "plank"}]}),
                (small, {"total_objects": 2, "objects": [{"prompt": "plank"}, {"prompt": "hand"}]})]))
            index, _, _ = masks.scan_frames_for_objects(
                processor, ["plank", "hand"], segmenter, detector,
                num_frames_to_scan=2, prefer_prompt_coverage=enabled,
                bbox_object_desc="plank and hand")
            self.assertEqual(index, expected)


class InstanceContextTests(unittest.TestCase):
    def test_context_is_per_instance_and_does_not_mutate_shared_prompts(self):
        original = tracking_prompts("pink", "cyan")
        saved = copy.deepcopy(original)
        focused = prompt_vlm.instance_focused_prompts(original, "process_0038_9", "0", "pink",
                    {"desc": "triangle-shaped ruler", "initial_state": "held steady"})
        for name in ["state_change", "action", "interaction"]:
            text = focused[name][0][1]
            self.assertIn("process_0038_9", text)
            self.assertIn("triangle-shaped ruler", text)
            self.assertIn("held steady", text)
            self.assertIn("pink", text)
        self.assertIn("STATE_CHANGED: no", focused["state_change"][0][1])
        other = prompt_vlm.instance_focused_prompts(original, "process_0038_1", "0", "pink",
                                                  {"desc": "plank"})
        self.assertNotIn("process_0038_9", other["state_change"][0][1])
        self.assertEqual(original, saved)

    def test_visibility_is_one_decision_without_change_context(self):
        original = tracking_prompts("pink", "cyan-blue")
        focused = prompt_vlm.instance_focused_prompts(original, "sample_2", "0", "pink",
                                                     {"desc": "ruler", "initial_state": "stationary"})
        self.assertEqual(focused["frame_check"], original["frame_check"])
        text = focused["frame_check"][0][1]
        self.assertIn("pink", text)
        self.assertIn("cyan-blue", text)
        self.assertIn('Return "yes" only if both objects are clearly visible.', text)
        self.assertIn('return exactly one JSON string: "yes" or "no"', text)
        self.assertIn("Do not return a JSON object", text)
        self.assertNotIn("Current tracked instance", text)
        self.assertNotIn("pencil", text)
        self.assertNotIn("STATE_CHANGED", text)
        for name in ["identify", "semantic_class"]:
            self.assertIn("sample_2", focused[name][0][1])
            self.assertNotIn("When describing a change", focused[name][0][1])

    def test_visibility_string_parses_but_per_color_dictionary_still_fails(self):
        text = tracking_prompts("pink", "cyan-blue")["frame_check"][0][1]
        blocks = [{"type": "text", "text": text}]
        for answer in ["yes", "no"]:
            raw = '<think>Visibility check.</think><answer>' + json.dumps(answer) + '</answer>'
            self.assertEqual(parse_worker_response(raw, "", blocks, "tracking"), answer)
        raw = ('<think>Visibility check.</think><answer>'
               '{"pink_visible":"yes","cyan_blue_visible":"yes"}</answer>')
        with self.assertRaisesRegex(ValueError, "require yes or no"):
            parse_worker_response(raw, "", blocks, "tracking")

    def test_initial_identification_has_identity_without_invented_description(self):
        focused = prompt_vlm.instance_focused_prompts(tracking_prompts("pink", "cyan"), "sample_2", "0", "pink")
        self.assertIn("sample_2", focused["identify"][0][1])
        self.assertIn("unknown (not yet identified)", focused["identify"][0][1])

    def detect(self, answer):
        prompts = prompt_vlm.instance_focused_prompts(tracking_prompts("pink", "cyan"), "sample_9", "0", "pink",
                                                    {"desc": "ruler", "initial_state": "stationary"})
        from utils import bmask_to_rle
        mask = bmask_to_rle(np.ones((4, 4), dtype=bool))
        data = {"prediction": {str(i): {"0": mask} for i in range(5)}}
        with patch.object(prompt_vlm.imageio, "imread", return_value=np.zeros((4, 4, 3), dtype=np.uint8)), \
                patch.object(prompt_vlm, "get_masked_image", side_effect=lambda image, *a: image), \
                patch.object(prompt_vlm, "call_vlm", return_value=answer) as call:
            events = prompt_vlm.detect_state_changes(None, "mock", ["unused"] * 5, data, "0",
                         np.array([255, 0, 0]), "pink", prompts, sample_interval=2)
        self.assertEqual(call.call_count, 2)
        for request in call.call_args_list:
            content = request.kwargs["content_data"]
            self.assertEqual(len(content), 3)  # Prompt and two frames; no new event history.
            self.assertIn("sample_9", content[0][1])
            self.assertIn('"initial_description": "ruler"', content[0][1])
        return events

    def test_events_and_intervals_are_not_merged_or_deduplicated(self):
        events = self.detect("STATE_CHANGED: yes\nCHANGE_TYPE: movement\nCHANGE_DESCRIPTION: The ruler moves.")
        self.assertEqual([(e["start_frame"], e["end_frame"]) for e in events], [(0, 2), (2, 4)])
        self.assertEqual(events[0]["description"], events[1]["description"])

    def test_no_change_still_adds_no_event(self):
        self.assertEqual(self.detect("STATE_CHANGED: no\nCHANGE_TYPE: none\nCHANGE_DESCRIPTION: The ruler stays still."), [])

    def test_new_policy_configuration_rejects_old_run(self):
        old = {"distillation": {"api": "responses"}}
        saved = resolve_run(old, "mock", "")
        for key, value in [("segment_target_policy", "question_relevant_v1"),
                           ("track_instance_policy", "instance_focus_v1")]:
            new = copy.deepcopy(old)
            new["distillation"][key] = value
            with self.assertRaisesRegex(ValueError, "new output directory"):
                resolve_run(new, "mock", "", saved)


if __name__ == "__main__":
    unittest.main()
