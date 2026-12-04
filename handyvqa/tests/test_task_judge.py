import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from task_data import dumps, read
from task_judge import judge_report, validate_judgement


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.row = {"question_id": "state_1", "question_type": "state", "question": "Which side is visible?",
                    "options": ["face", "back"], "answer_idx": [0]}
        self.report = {"report": "The face is visible.", "answer": 1, "confidence": 0.99, "run_signature": "fixture"}
        self.cfg = {"distillation": {"api": "responses", "judge_model": "gpt-4.1"}}
        self.requests = []
        self.raw = dumps({"score": 0.9, "reason": "The report supports the accepted face option."})
        self.client = types.SimpleNamespace(responses=types.SimpleNamespace(create=self.create),
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=self.chat_create)))
        env = patch.dict(os.environ, {"OVAD_VLM_BASE_URL": "https://example.invalid/v1"})
        env.start()
        self.addCleanup(env.stop)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return types.SimpleNamespace(output_text=self.raw)

    def chat_create(self, **kwargs):
        self.requests.append(kwargs)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=self.raw))])

    def judge(self):
        return judge_report(self.row, self.report, self.cfg, self.root, client=self.client)

    def test_correct_answers_never_call_judge(self):
        self.report["answer"] = 0
        with self.assertRaisesRegex(ValueError, "correct selected option"):
            self.judge()
        self.assertEqual(self.requests, [])

    def test_request_uses_gt_and_report_not_confidence_as_score(self):
        result = self.judge()
        self.assertEqual(result["score"], 0.9)
        self.assertNotEqual(result["score"], self.report["confidence"])
        self.assertEqual(self.requests[0]["model"], "gpt-4.1")
        saved = read(result["path"])
        self.assertEqual(saved["input"]["accepted_indices"], [0])
        self.assertEqual(saved["input"]["accepted_options"], ["face"])
        self.assertEqual(saved["input"]["candidate"]["report"], self.report["report"])
        self.assertEqual(saved["response"], self.raw)

    def test_cached_result_is_reparsed_without_new_call(self):
        result = self.judge()
        before = Path(result["path"]).read_bytes()
        self.assertEqual(self.judge(), result)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(Path(result["path"]).read_bytes(), before)

    def test_model_gt_and_report_changes_do_not_reuse_old_judgement(self):
        paths = [self.judge()["path"]]
        self.cfg["distillation"]["judge_model"] = "mock-other"
        paths.append(self.judge()["path"])
        self.row["options"][0] = "front face"
        paths.append(self.judge()["path"])
        self.report["report"] = "A card is visible."
        paths.append(self.judge()["path"])
        self.report["run_signature"] = "new-attempt"
        paths.append(self.judge()["path"])
        self.assertEqual(len(set(paths)), 5)
        self.assertEqual(len(self.requests), 5)

    def test_chat_api(self):
        self.cfg["distillation"]["api"] = "chat"
        self.assertEqual(self.judge()["score"], 0.9)
        self.assertIn("messages", self.requests[0])

    def test_invalid_scores_and_schema_fail(self):
        values = [{"score": score, "reason": "test"} for score in (True, None, "0.9", -1, 1.1, float("nan"), float("inf"))]
        values += [{"score": 0.9}, {"score": 0.9, "reason": ""}, {"score": 0.9, "reason": "ok", "extra": 1}]
        for value in values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_judgement(value)

    def test_invalid_raw_response_is_saved_and_not_silently_replaced(self):
        self.raw = "not JSON"
        with self.assertRaisesRegex(ValueError, "Invalid judge result"):
            self.judge()
        raw_path = next((self.root / "judge").glob("*.private.json"))
        self.assertEqual(read(raw_path)["response"], self.raw)
        with self.assertRaises(ValueError):
            self.judge()
        self.assertEqual(len(self.requests), 1)

    def test_api_error_does_not_expose_server_body_or_return_fake_score(self):
        self.client.responses.create = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("sensitive server body"))
        with self.assertRaises(RuntimeError) as error:
            self.judge()
        self.assertNotIn("sensitive server body", str(error.exception))
        for path in self.root.rglob("*.json"):
            self.assertNotIn("sensitive server body", path.read_text())

    def test_score_boundaries_are_valid(self):
        for score in (0, 0.7, 1):
            self.assertEqual(validate_judgement({"score": score, "reason": "test"})["score"], score)
