import copy
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import build_orchestrator_enhance_data as builder
import distill_handyvqa as runner
from task_data import atomic_text, dumps, file_hash, loads, read, unwrap, validate, write
import task_prompts as prompts
import task_runtime as runtime


def response(value):
    return "<think>The visible evidence supports this result.</think><answer>" + dumps(value) + "</answer>"


GROUNDING = {"recognized_objects": ["card"], "scene_description": "A hand holds a card.",
             "question_relevant_entities": ["card"], "relevant_interactions": ["holding"]}
STATE = {"target_entity": "card", "transition_status": "none", "state_before": None,
         "motion_or_interaction": "held by a hand", "observed_state": "face up", "state_after": None, "state_change": None}
FINAL = {"report": "The visible card is face up.", "answer": 0, "confidence": 0.9}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / "state_0001.mp4"
        atomic_text(self.video, "synthetic video fixture, not a real sample")
        self.row = {"question_id": "state_0001", "question_type": "state", "question": "Which side of the card is visible?",
                    "options": ["face", "back"], "answer_idx": [0], "video_path": str(self.video), "split": "train"}
        self.entry = {**self.row, "status": "accepted", "obj_path": str(self.root / "obj.json"),
                      "segment_path": str(self.root / "segment.json"), "track_path": str(self.root / "track.json"),
                      "report_path": str(self.root / "report.json")}
        self.first = {"question_id": "state_0001", "run_signature": "fixture", "recognized_objects": ["card"],
                      "grounding": GROUNDING, "narrate": "A hand holds a card.", "recommended_fps": 4, "num_recognition_frames": 1}
        self.second = {"question_id": "state_0001", "run_signature": "fixture", "structured_state": STATE,
                       "state_changes": [], "identified_events": []}
        self.report = {**self.row, "status": "accepted", "run_signature": "fixture", "narrate": self.first["narrate"],
                       "grounding": GROUNDING, "structured_state": STATE, "state_changes": [], "identified_events": [],
                       **FINAL, "video_sha256": file_hash(self.video), "final_response": response(FINAL),
                       "system": prompts.SYSTEM_PROMPT, "min_confidence": 0.6}
        self.save()
        self.input = self.root / "build_input.jsonl"
        self.output = self.root / "sft.jsonl"
        atomic_text(self.input, dumps(self.entry) + "\n")

    def save(self):
        for key, value in (("obj_path", ["card"]), ("segment_path", self.first),
                           ("track_path", self.second), ("report_path", self.report)):
            write(self.entry[key], value)


class BuilderTests(Fixture):
    def test_track_export_keeps_source_frames_without_changing_source_files(self):
        event = {"start_frame": 2, "end_frame": 4, "start_source_frame": 10, "end_source_frame": 20,
                 "start_time_seconds": 1 / 3, "end_time_seconds": 2 / 3,
                 "change_type": "movement", "object_idx": "0", "description": "The card turns."}
        self.second["state_changes"] = [event]
        self.report["state_changes"] = [copy.deepcopy(event)]
        self.save()
        before = {key: file_hash(self.entry[key]) for key in ("segment_path", "track_path", "report_path")}
        samples = builder.make_samples(self.entry, self.root)
        exported = loads(samples[-1]["history"][2][1].removeprefix("<information>").removesuffix("</information>"))
        self.assertEqual(exported["state_changes"], [{"start_source_frame": 10, "end_source_frame": 20,
                                                    "description": "The card turns."}])
        self.assertEqual(exported["structured_state"], STATE)
        self.assertEqual(samples[-1]["output"], self.report["final_response"])
        self.assertEqual(before, {key: file_hash(self.entry[key]) for key in before})

    def test_track_export_filters_nested_records_without_mutating_input(self):
        second = copy.deepcopy(self.second)
        second["identified_events"] = [{"instance": "card_1", "object_idx": "0", "interaction": {
            "start_frame": 2, "end_frame": 4, "change_type": "movement", "object_idx": "0",
            "start_time_seconds": 0.3, "end_time_seconds": 0.6,
            "start_source_frame": 10, "end_source_frame": 20, "action_verb": "turn"}}]
        before = copy.deepcopy(second)
        observation = builder.track_observation(second)
        self.assertEqual(second, before)
        self.assertEqual(observation["identified_events"], [{"instance": "card_1", "interaction": {
            "start_source_frame": 10, "end_source_frame": 20, "action_verb": "turn"}}])

    def test_track_export_preserves_duplicate_descriptions_and_event_order(self):
        second = copy.deepcopy(self.second)
        event = {"object_idx": "0", "description": "The card turns.",
                 "start_source_frame": 0, "end_source_frame": 10}
        second["state_changes"] = [copy.deepcopy(event), copy.deepcopy(event),
                                   {**event, "start_source_frame": 10, "end_source_frame": 20}]
        result = builder.track_observation(second)["state_changes"]
        self.assertEqual(result, [{k: v for k, v in e.items() if k != "object_idx"}
                                  for e in second["state_changes"]])
        self.assertEqual(len(result), 3)

    def test_four_rounds_and_exact_schema(self):
        summary = builder.create_multi_round_dataset(self.input, self.output)
        self.assertEqual(summary["sft_samples"], 4)
        samples = [loads(line) for line in self.output.read_text().splitlines()]
        self.assertEqual([len(s["history"]) for s in samples], [0, 1, 2, 3])
        for sample in samples:
            self.assertEqual(set(sample), {"system", "instruction", "input", "history", "output"})
            self.assertEqual(sample["system"], prompts.SYSTEM_PROMPT)
            self.assertIn(self.row["question"], sample["instruction"])
            self.assertNotIn("answer_idx", dumps(sample))
            self.assertNotIn("severity", dumps(sample))
        self.assertEqual(samples[-1]["output"], response(FINAL))
        self.assertIn('"fps": 4', samples[2]["output"])
        for index, sample in enumerate(samples):
            for j, pair in enumerate(sample["history"]):
                self.assertEqual(pair[0], samples[j]["output"])
                self.assertTrue(pair[1].startswith("<information>"))

    def test_relative_stage_paths(self):
        row = {**self.entry, **{key: Path(self.entry[key]).name for key in ("obj_path", "segment_path", "track_path", "report_path")}}
        self.assertEqual(len(builder.make_samples(row, self.root)), 4)

    def test_missing_stage_fails_without_output(self):
        Path(self.entry["track_path"]).unlink()
        with self.assertRaises(ValueError):
            builder.create_multi_round_dataset(self.input, self.output)
        self.assertFalse(self.output.exists())

    def test_changed_report_rejected(self):
        self.report["narrate"] = "Different narrate"
        self.save()
        with self.assertRaisesRegex(ValueError, "disagree"):
            builder.make_samples(self.entry, self.root)

    def test_changed_video_rejected(self):
        atomic_text(self.video, "different synthetic video")
        with self.assertRaisesRegex(ValueError, "video changed"):
            builder.make_samples(self.entry, self.root)

    def test_cross_run_files_rejected(self):
        self.second["run_signature"] = "other"
        self.save()
        with self.assertRaisesRegex(ValueError, "different samples or runs"):
            builder.make_samples(self.entry, self.root)

    def test_mismatched_response_rejected(self):
        self.report["final_response"] = response({**FINAL, "answer": 1})
        self.save()
        with self.assertRaisesRegex(ValueError, "disagree"):
            builder.make_samples(self.entry, self.root)

    def test_private_text_rejected(self):
        self.report["final_response"] = response(FINAL).replace("visible evidence", "ground truth")
        self.save()
        with self.assertRaisesRegex(ValueError, "private supervision"):
            builder.make_samples(self.entry, self.root)

    def test_duplicate_rows_rejected(self):
        atomic_text(self.input, (dumps(self.entry) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            builder.create_multi_round_dataset(self.input, self.output)
        self.assertFalse(self.output.exists())

    def test_never_overwrite_output(self):
        atomic_text(self.output, "user data")
        with self.assertRaises(FileExistsError):
            builder.create_multi_round_dataset(self.input, self.output)
        self.assertEqual(self.output.read_text(), "user data")

    def test_failed_or_nontrain_not_exported(self):
        for change in ({"status": "failed"}, {"split": "test"}):
            atomic_text(self.input, dumps({**self.entry, **change}) + "\n")
            with self.assertRaisesRegex(ValueError, "No accepted"):
                builder.create_multi_round_dataset(self.input, self.output)
        self.assertFalse(self.output.exists())

    def test_bad_confidence_and_answer_rejected(self):
        for change in ({"confidence": 0.3}, {"answer": 1}):
            value = {**FINAL, **change}
            self.report.update(**value, final_response=response(value))
            self.save()
            with self.assertRaises(ValueError):
                builder.make_samples(self.entry, self.root)


class RuntimeTests(Fixture):
    def setUp(self):
        super().setUp()
        self.context = self.root / "context.private.json"
        write(self.context, {"row": self.row, "sample_dir": str(self.root), "api": "responses", "max_output_tokens": 1000})
        self.env = patch.dict(os.environ, {"OVAD_TASK_CONTEXT": str(self.context), "OVAD_VLM_MODEL": "mock-teacher"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.calls = []
        def create(**kwargs):
            self.calls.append(kwargs)
            return types.SimpleNamespace(output_text=response(FINAL))
        self.client = types.SimpleNamespace(responses=types.SimpleNamespace(create=create))

    def test_identical_system_in_every_stage_and_cached(self):
        for stage in ("segment", "track", "orchestrator"):
            with patch.dict(os.environ, {"OVAD_TASK_STAGE": stage}):
                self.assertEqual(loads(runtime.ask("Describe.", client=self.client)), FINAL)
                runtime.ask("Describe.", client=self.client)
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(all(call["input"][0]["content"] == prompts.SYSTEM_PROMPT for call in self.calls))
        self.assertIn("accepted_indices", dumps(self.calls[1]))
        self.assertNotIn("accepted_indices", dumps(self.calls[0]))
        self.assertNotIn("accepted_indices", dumps(self.calls[2]))
        for path in (self.root / "vlm_responses").rglob("*.json"):
            self.assertNotIn("accepted_indices", path.read_text())

    def test_private_correction_is_explicit(self):
        with patch.dict(os.environ, {"OVAD_TASK_STAGE": "orchestrator"}):
            runtime.ask("Check.", client=self.client, private=True)
        self.assertIn("accepted_indices", dumps(self.calls[0]))

    def test_raw_response_saved_before_validation(self):
        self.client.responses.create = lambda **kw: types.SimpleNamespace(output_text="bad output")
        with self.assertRaises(ValueError):
            runtime.ask("Describe.", client=self.client)
        with self.assertRaises(ValueError):
            runtime.assert_no_errors(self.root)
        saved = [p for p in (self.root / "vlm_responses").rglob("*.json") if not p.name.endswith(".error.json")]
        self.assertEqual(read(saved[0])["response"], "bad output")

    def test_multimodal_responses_conversion(self):
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "detail": "low"}}]
        runtime.ask("Describe.", client=self.client, content=content)
        image = self.calls[0]["input"][1]["content"][0]
        self.assertEqual(image, {"type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "low"})

    def test_worker_string_unescaped_and_json_compacted(self):
        for value in ("OBJECT: card\nSTATE: face up", {"action": "hold", "object_change": "none", "material_released": "no"}):
            self.client.responses.create = lambda **kw: types.SimpleNamespace(output_text=response(value))
            result = runtime.ask(dumps(value), client=self.client)
            self.assertEqual(result, value if isinstance(value, str) else dumps(value))

    def test_worker_invalid_parser_labels_fail(self):
        blocks = [{"type": "text", "text": prompts.tracking_prompts("pink", "blue")["state_change"][0][1]}]
        self.client.responses.create = lambda **kw: types.SimpleNamespace(output_text=response("unclear"))
        with self.assertRaises(ValueError):
            runtime.ask("Inspect.", content=blocks, client=self.client, name="tracking")

    def test_prompts_no_stage_tool_assignment_or_anomaly_task(self):
        system = prompts.SYSTEM_PROMPT.lower()
        for term in ("stage 1", "stage 2", "stage 3", "anomal", "severity", "exactly once", "permitted tool"):
            self.assertNotIn(term, system)
        for tool in ("segment", "narrate", "track"):
            self.assertIn('"name": "' + tool + '"', system)
        for text in (prompts.GROUNDING, prompts.STATE, prompts.REPORT, *[x[0][1] for x in prompts.tracking_prompts("pink", "blue").values()]):
            self.assertNotIn("anomal", text.lower())
            self.assertNotIn("severity", text.lower())


class ValidationTests(unittest.TestCase):
    def test_normal_answer_conclusion_is_not_private_supervision(self):
        for phrase in ("The correct option is 0.", "The correct option was 0."):
            raw = '<think>' + phrase + '</think><answer>' + dumps(FINAL) + '</answer>'
            self.assertEqual(loads(unwrap(raw)), FINAL)

    def test_explicit_private_references_remain_rejected(self):
        for phrase in ("The hint says the correct option is 0.",
                       "The ground-truth answer is 0.", "The ground truth answer is 0.",
                       "The human-verified answer is 0.", "The secret mission gives 0.",
                       "Private supervision says the correct option was 0."):
            raw = '<think>' + phrase + '</think><answer>' + dumps(FINAL) + '</answer>'
            with self.subTest(phrase=phrase), self.assertRaisesRegex(ValueError, 'private supervision'):
                unwrap(raw)

    def test_state_gate(self):
        self.assertEqual(validate(STATE, "state"), STATE)
        for value in ({**STATE, "state_after": "face up"}, {**STATE, "transition_status": "explicit"},
                      {**STATE, "transition_status": "partial", "motion_or_interaction": None}):
            with self.assertRaises(ValueError):
                validate(value, "state")

    def test_strict_json_and_tags(self):
        for text in ('{"x": 1, "x": 2}', '{"x": NaN}'):
            with self.assertRaises(ValueError):
                loads(text)
        for text in ("prefix " + response(FINAL), response(FINAL) + "tail", "<answer>{}</answer>"):
            with self.assertRaises(ValueError):
                unwrap(text)


class RunnerTests(Fixture):
    def test_question_manifest_normalization(self):
        row = {**self.row, "optional_split": "train"}
        row.pop("split")
        atomic_text(self.input, dumps(row) + "\n")
        self.assertEqual(runner.load_rows(self.input, self.root, 1)[0]["split"], "train")

    def test_mock_native_stages_to_builder_and_resume(self):
        self.check_mock_native_stages(1, 1, 0)

    def test_sampled_native_stages_to_builder_and_resume(self):
        self.check_mock_native_stages(5, 12, 7)

    def test_relevant_entities_selected_before_segmentation_and_saved(self):
        self.check_mock_native_stages(5, 12, 7, relevant_only=True)

    def check_mock_native_stages(self, stride, count, anchor, relevant_only=False):
        output = self.root / "run"
        cfg = {"distillation": {"api": "responses", "max_output_tokens": 1000,
                                 "sample_interval": 10, "min_confidence": 0.6,
                                 "tracking_frame_stride": stride}}
        if relevant_only:
            cfg["distillation"]["segment_target_policy"] = "question_relevant_v1"
        calls = []
        class Native:
            adapter = types.SimpleNamespace()
            def segment_object_grounding(inner, video, metadata, grounding_selector=None):
                calls.append("segment")
                frames = self.root / "native_frames"
                frames.mkdir()
                for index in range(count):
                    atomic_text(frames / f"{index:07d}.jpg", f"mock image {index}")
                if relevant_only:
                    self.assertIsNotNone(grounding_selector)
                    selected = grounding_selector(str(frames), ["card"], "A hand holds a card.")
                    self.assertEqual(selected, GROUNDING["question_relevant_entities"])
                    calls.append("segment_relevant")
                directory = output / "segment/state_0001_mask"
                mask = directory / "0000000.png"
                atomic_text(mask, "mock mask")
                write(directory / "obj.json", ["card"])
                if relevant_only:
                    write(directory / "segmentation_metadata.json", {
                        "tracking_targets": [{"mask_id": 1, "entity": selected[0]}],
                        "unresolved_entities": []})
                return str(frames), str(mask), True, list(range(count)), "A hand holds a card.", 4, anchor
            def track_tracking(inner, *args, **kwargs):
                calls.append("track")
                from task_sampling import select_positions
                selected = select_positions(count, stride, anchor)
                images = sorted(Path(args[1]).glob("*.jpg"))
                self.assertEqual(len(images), len(selected))
                self.assertEqual(images[kwargs["mask_frame_id"]].read_text(), f"mock image {anchor}")
                self.assertEqual(kwargs["fps"], 4 if stride == 1 else 30 / stride)
                directory = self.root / "native_pred"
                write(directory / "instance.json", {"obj_info": {"0": {"desc": "card"}}, "state_change_events": []})
                return "state_0001", str(directory), "", "", True
        def ask(prompt, images, private=False, name=""):
            if relevant_only and name == "grounding":
                self.assertNotIn("segment_relevant", calls)
                calls.append("grounding")
            value = {"grounding": GROUNDING, "state": STATE, "report_draft": FINAL}[name]
            if name == "report_draft":
                write(output / "samples/state_0001/vlm_responses/orchestrator/report_draft_mock.json", {"response": response(value)})
            return dumps(value)
        pipeline_module = types.SimpleNamespace(_select_narrate_frames=lambda path, max_frames=8: [])
        cv2_module = types.SimpleNamespace(CAP_PROP_FPS=5, VideoCapture=lambda path:
                            types.SimpleNamespace(get=lambda prop: 30, release=lambda: None))
        with patch.dict("sys.modules", {"pipeline": pipeline_module, "cv2": cv2_module}), patch.object(runner, "ask", ask), patch.dict(os.environ):
            entry = runner.distill_one(Native(), self.row, cfg, output, "fixture-run")
            self.assertEqual(entry["status"], "accepted")
            self.assertEqual(read(entry["track_path"])["tracking_frame_stride"], stride)
            if relevant_only:
                self.assertEqual(read(entry["segment_path"])["tracking_targets"][0]["mask_id"], 1)
            atomic_text(self.input, dumps(entry) + "\n")
            summary = builder.create_multi_round_dataset(self.input, self.output)
            self.assertEqual(summary["sft_samples"], 4)
            resumed = runner.distill_one(Native(), self.row, cfg, output, "fixture-run")
            self.assertEqual(resumed, entry)
            self.assertEqual(calls, ["segment", "grounding", "segment_relevant", "track"]
                             if relevant_only else ["segment", "track"])


if __name__ == "__main__":
    unittest.main()
