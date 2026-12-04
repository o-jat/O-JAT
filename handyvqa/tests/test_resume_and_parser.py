import importlib.util
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from task_data import atomic_text, digest, dumps, file_hash, read, write
from task_prompts import tracking_prompts
import task_resume as resume
import task_runtime as runtime


IDENTITY = {"OBJECT": "card", "STATE": "being flipped or turned, one side visible", "MATERIAL": "unknown",
            "BBOX": "in the hand outlined with a pink contour, center right of the image"}
CHANGES = {"STATE_CHANGED": "yes", "CHANGE_TYPE": "movement", "CHANGE_DESCRIPTION": "The card turns over."}
INTERACTION = {"CONTACT_TYPE": "grip", "FORCE_DIRECTION": "unknown", "VISIBLE_EFFECT": "card turns", "ACTION_VERB": "turn"}


def blocks(kind):
    return [{"type": "text", "text": tracking_prompts("pink", "cyan-blue")[kind][0][1]}]


def response(value):
    return "<think>The card is visible.</think><answer>" + dumps(value) + "</answer>"


class ParserTests(unittest.TestCase):
    def test_all_label_tasks_accept_json_objects_and_text(self):
        for kind, value in (("identify", IDENTITY), ("state_change", CHANGES), ("interaction", INTERACTION)):
            expected = "\n".join(f"{key}: {item}" for key, item in value.items())
            for payload in (value, expected, "\n  " + expected.replace("\n", "\n  ") + "\n"):
                with self.subTest(kind=kind, payload=type(payload).__name__):
                    result = runtime.parse_worker_response(response(payload), "", blocks(kind), "tracking")
                    self.assertEqual(result, expected)

    def test_native_unquoted_text_is_accepted(self):
        expected = "\n".join(f"{key}: {item}" for key, item in IDENTITY.items())
        raw = "<think>The card is visible.</think><answer>" + expected + "</answer>"
        self.assertEqual(runtime.parse_worker_response(raw, "", blocks("identify"), "tracking"), expected)

    def test_multiline_json_values_normalized_to_single_label_lines(self):
        value = {**IDENTITY, "STATE": "held\nface up"}
        output = runtime.parse_worker_response(response(value), "", blocks("identify"), "tracking")
        self.assertIn("STATE: held face up", output)
        self.assertEqual(len(output.splitlines()), 4)

    def test_invalid_fields_fail_without_inventing_values(self):
        bad = [dict(IDENTITY, OBJECT=None), dict(IDENTITY, BBOX=[]), dict(IDENTITY, STATE=""),
               {key: value for key, value in IDENTITY.items() if key != "MATERIAL"},
               [IDENTITY]]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                runtime.parse_worker_response(response(value), "", blocks("identify"), "tracking")

    def test_duplicates_and_invalid_json_are_not_repaired(self):
        text = "\n".join(f"{key}: {item}" for key, item in IDENTITY.items()) + "\nOBJECT: other"
        for payload in (dumps(text), '{"OBJECT":"card","OBJECT":"cup"}', '{bad json}'):
            raw = "<think>Visible object.</think><answer>" + payload + "</answer>"
            with self.assertRaises(ValueError):
                runtime.parse_worker_response(raw, "", blocks("identify"), "tracking")

    def test_state_changed_enum_is_still_strict(self):
        for value in ("maybe", True, None):
            with self.assertRaises(ValueError):
                runtime.parse_worker_response(response({**CHANGES, "STATE_CHANGED": value}), "", blocks("state_change"), "tracking")

    def test_action_json_and_yes_no_keep_native_formats(self):
        value = {"action": "turn", "object_change": "face visible", "material_released": "no"}
        self.assertEqual(runtime.parse_worker_response(response(value), "", blocks("action"), "tracking"), dumps(value))
        for value in ("yes", "no"):
            self.assertEqual(runtime.parse_worker_response(response(value), "", blocks("frame_check"), "tracking"), value)

    def test_cached_json_is_reparsed_without_api_or_raw_rewrite(self):
        with tempfile.TemporaryDirectory() as name, patch.dict(os.environ):
            root = Path(name)
            context = root / "context.json"
            write(context, {"row": {"question_id": "state_0144", "question": "Which side is visible?",
                                    "options": ["face", "back"], "answer_idx": [0]},
                            "sample_dir": str(root), "api": "responses", "max_output_tokens": 1000})
            os.environ.update(OVAD_TASK_CONTEXT=str(context), OVAD_VLM_MODEL="mock", OVAD_TASK_STAGE="stage2")
            requests = []
            def create(**kwargs):
                requests.append(kwargs)
                return types.SimpleNamespace(output_text=response(IDENTITY))
            client = types.SimpleNamespace(responses=types.SimpleNamespace(create=create))
            result = runtime.ask("Identify.", content=blocks("identify"), client=client, name="tracking")
            cache = next((root / "vlm_responses/stage2").glob("*.json"))
            before = file_hash(cache)
            error = cache.with_suffix(".error.json")
            write(error, {"error_type": "ValueError", "signature": read(cache)["signature"]})
            client.responses.create = lambda **kw: self.fail("Cache replay must not call the API")
            replay = runtime.ask("Identify.", content=blocks("identify"), client=client, name="tracking")
            self.assertEqual(replay, result)
            self.assertEqual(file_hash(cache), before)
            self.assertEqual(read(cache)["response"], response(IDENTITY))
            self.assertEqual(len(requests), 1)
            self.assertFalse(error.exists())


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"distillation": {"api": "responses", "sample_interval": 10}}
        self.runtime = {"model": "model", "fps": 5}
        self.original = {"signature": "legacy-opaque-batch-id", "model": "model", "api": "responses"}

    def test_legacy_run_keeps_data_identifier_without_code_checks(self):
        result = resume.resolve_run(self.cfg, "model", "endpoint", self.original,
                                    saved_runtime=self.runtime, expected_runtime=self.runtime)
        self.assertEqual(result["signature"], self.original["signature"])
        self.assertIn("input_signature", result)
        self.assertEqual(resume.resolve_run(self.cfg, "model", "endpoint", result), result)

    def test_task_configuration_changes_still_fail(self):
        saved = resume.resolve_run(self.cfg, "model", "endpoint")
        for cfg, model, endpoint in (({"distillation": {"api": "responses", "sample_interval": 5}}, "model", "endpoint"),
                                      (self.cfg, "different", "endpoint"), (self.cfg, "model", "different")):
            with self.assertRaises(ValueError):
                resume.resolve_run(cfg, model, endpoint, saved)

    def test_legacy_config_missing_or_changed_is_rejected(self):
        for saved_runtime in (None, {"model": "model", "fps": 3}):
            with self.assertRaises(ValueError):
                resume.resolve_run(self.cfg, "model", "endpoint", self.original,
                                   saved_runtime=saved_runtime, expected_runtime=self.runtime)

    def test_new_identity_contains_only_config_model_and_endpoint(self):
        new = resume.resolve_run(self.cfg, "model", "endpoint")
        expected = digest({"config": self.cfg, "model": "model", "endpoint": "endpoint"})
        self.assertEqual(new, {"signature": expected, "input_signature": expected})
        self.assertEqual(resume.resolve_run(self.cfg, "model", "endpoint", new), new)


@unittest.skipUnless(importlib.util.find_spec("PIL") and importlib.util.find_spec("yaml"), "Use a configured worker Python")
class TrackingResumeTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.qid = "state_0144"
        self.work = self.root / "work"
        self.frames = self.work / "frames" / self.qid
        for index in range(2):
            atomic_text(self.frames / f"{index:07d}.jpg", "fixture")
        self.mask = self.root / "mask.png"
        mask = Image.new("P", (2, 2))
        mask.putpalette([channel for index in range(256) for channel in (index, index, index)])
        mask.putdata([0, 1, 2, 255])
        mask.save(self.mask)
        custom = {"image_dir": str(self.work / "frames"), "image_format": "*.jpg", "fps": 5}
        write(self.work / "configs" / f"custom_{self.qid}.yaml",
              {"paths": {"outdir": str(self.work / "_pred_out")}, "datasets": {"custom": custom}})
        self.first = {"frames_dir": str(self.frames), "source_frame_indices": [0, 1],
                      "recommended_fps": 5, "mask_path": str(self.mask), "mask_frame_id": 1}
        self.raw = self.work / "_pred_out" / f"custom-{self.qid}-Ours"
        self.semantic = self.work / "_pred_out" / f"custom-{self.qid}-Ours_mock"
        self.value = {"prediction": {"0": {}, "1": {}}, "supix_masks": {"0": {}, "1": {}}}
        for index in (1, 2):
            write(self.raw / f"{self.qid}_{index}.json", self.value)
        self.cfg = {"distillation": {"tracking_python": "tracking-python"}}

    def complete(self):
        for index in (1, 2):
            write(self.semantic / f"{self.qid}_{index}.json",
                  {**self.value, "obj_info": {"0": {"desc": "card"}}, "state_change_events": []})

    def test_reuses_raw_predictions_and_only_starts_semantic_worker(self):
        checkpoint = resume.tracking_checkpoint(self.root, self.qid, self.first, "mock")
        self.assertEqual(checkpoint["instances"], 2)
        self.assertFalse(checkpoint["complete"])
        def execute(command, **kwargs):
            self.assertIn("prompt_vlm.py", command[1])
            self.assertNotIn("quick_run.py", dumps(command))
            self.assertNotIn("TubeletGraph/run.py", dumps(command))
            self.assertIn("--mask_frame_id", command)
            self.complete()
            return types.SimpleNamespace(returncode=0)
        with patch.object(resume.subprocess, "run", side_effect=execute) as call:
            path = resume.resume_tracking(self.root, self.cfg, self.root, self.qid, self.first, "mock")
        self.assertEqual(path, str(self.semantic))
        self.assertEqual(call.call_count, 1)

    def test_complete_semantics_start_no_worker(self):
        self.complete()
        with patch.object(resume.subprocess, "run", side_effect=AssertionError("No worker expected")):
            path = resume.resume_tracking(self.root, self.cfg, self.root, self.qid, self.first, "mock")
        self.assertEqual(path, str(self.semantic))

    def test_partial_or_corrupt_native_predictions_are_not_reused(self):
        path = self.raw / f"{self.qid}_1.json"
        for value in ({"prediction": {"0": {}}, "supix_masks": {"0": {}}}, {}):
            write(path, value)
            self.assertIsNone(resume.tracking_checkpoint(self.root, self.qid, self.first, "mock"))
        atomic_text(path, "{truncated")
        self.assertIsNone(resume.tracking_checkpoint(self.root, self.qid, self.first, "mock"))

    def test_missing_instance_is_not_reused(self):
        (self.raw / f"{self.qid}_2.json").unlink()
        self.assertIsNone(resume.tracking_checkpoint(self.root, self.qid, self.first, "mock"))

    def test_failed_semantics_retains_raw_outputs(self):
        before = {p.name: file_hash(p) for p in self.raw.glob("*.json")}
        with patch.object(resume.subprocess, "run", return_value=types.SimpleNamespace(returncode=1)), self.assertRaises(ValueError):
            resume.resume_tracking(self.root, self.cfg, self.root, self.qid, self.first, "mock")
        self.assertEqual(before, {p.name: file_hash(p) for p in self.raw.glob("*.json")})


if __name__ == "__main__":
    unittest.main()
