"""Offline tests for report semantic evaluation; no model requests."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from eval import llm_judge as judge
from task_data import dumps, read


class ReportJudgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.row = {"question_id": "state_1", "question_type": "state", "question": "What changes?",
                    "options": ["The door opens.", "The door closes.", "The door stays open."],
                    "answer_idx": [0], "private_hint": "SECRET"}
        self.result = {"score": .92, "semantic_correctness": 1, "information_completeness": .9,
                       "option_discrimination": .87, "reason": "Opening is clearly described."}
        self.raw = dumps(self.result)
        self.finish = "stop"
        self.status = "completed"
        self.requests = []
        self.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self.chat)),
            responses=SimpleNamespace(create=self.responses))

    def chat(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=self.finish,
                               message=SimpleNamespace(content=self.raw))])

    def responses(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(output_text=self.raw, status=self.status)

    def evaluate(self, report="The person opens the door.", **kwargs):
        config = dict(model="test-model", api="chat", endpoint="https://example.invalid/v1",
                      cache_dir=self.root, client=self.client)
        config.update(kwargs)
        return judge.judge_report(self.row, report, **config)

    def test_full_contents_and_only_relevant_data_enter_prompt(self):
        self.evaluate()
        request = self.requests[0]
        content = request["messages"][1]["content"]
        self.assertIn('**Ground-Truth Option Content:**\n"The door opens."', content)
        for option in self.row["options"]:
            self.assertIn(option, content)
        self.assertIn("The person opens the door.", content)
        self.assertNotIn("SECRET", content)
        self.assertEqual(request["response_format"], {"type": "json_object"})

    def test_cached_response_and_semantic_inputs_invalidate_cache(self):
        first = self.evaluate()
        self.assertEqual(first, self.evaluate())
        self.assertEqual(len(self.requests), 1)
        self.evaluate(model="different-model")
        self.evaluate(report="The door moves.")
        self.row["options"][1] = "The door is locked."
        self.evaluate()
        self.row["answer_idx"] = [1]
        self.evaluate()
        self.evaluate(endpoint="https://another.invalid/v1")
        self.assertEqual(len(self.requests), 6)
        with patch.object(judge, "SYSTEM_PROMPT", judge.SYSTEM_PROMPT + "\nNew rubric."):
            self.evaluate()
        self.assertEqual(len(self.requests), 7)

    def test_responses_api(self):
        self.assertEqual(self.evaluate(api="responses")["score"], .92)
        self.assertIn("input", self.requests[0])

    def test_custom_system_prompt_is_exact_and_invalidates_cache(self):
        first = self.evaluate()
        prompt = "Use this exact replacement rubric.\n"
        second = self.evaluate(system_prompt=prompt)
        self.assertEqual(self.requests[-1]["messages"][0], {"role": "system", "content": prompt})
        self.assertEqual(self.requests[0]["messages"][1], self.requests[1]["messages"][1])
        self.assertNotEqual(first["per_option"][0]["cache_path"], second["per_option"][0]["cache_path"])
        self.assertEqual(second, self.evaluate(system_prompt=prompt))
        self.assertEqual(len(self.requests), 2)
        with self.assertRaisesRegex(ValueError, "System prompt"):
            self.evaluate(system_prompt=" ")

    def test_every_score_is_strict_and_not_rounded_or_clamped(self):
        for field in judge.SCORE_FIELDS:
            for invalid in [True, None, "0.5", -.1, 1.01, float("nan"), float("inf"), .371]:
                with self.subTest(field=field, value=invalid), self.assertRaises(ValueError):
                    judge.validate_judgement({**self.result, field: invalid})
            for valid in [0, .37, .68, .92, 1]:
                result = judge.validate_judgement({**self.result, field: valid})
                self.assertEqual(result[field], valid)
        for value in [{}, {**self.result, "reason": " "}, {**self.result, "extra": 1}]:
            with self.assertRaises(ValueError):
                judge.validate_judgement(value)

    def test_malformed_responses_are_preserved_and_not_retried(self):
        for raw in ["```json\n" + dumps(self.result) + "\n```", "not JSON", None,
                    '{"score": 0.5, "score": 1}', dumps({**self.result, "score": .999})]:
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as cache:
                self.raw = raw
                before = len(self.requests)
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "Invalid judge JSON"):
                        self.evaluate(cache_dir=cache)
                self.assertEqual(len(self.requests), before + 1)
                self.assertEqual(read(next(Path(cache).glob("*.json")))["response"], raw)

    def test_truncated_response_is_rejected_even_if_json_valid(self):
        self.finish = "length"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.evaluate()
        self.status = "incomplete"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.evaluate(api="responses")

    def test_multiple_references_keep_winning_diagnostics(self):
        self.row["answer_idx"] = [0, 2]
        second = {**self.result, "score": .97, "information_completeness": .83, "reason": "Second option."}
        original = self.chat

        def varying_response(**kwargs):
            self.raw = dumps(self.result if not self.requests else second)
            return original(**kwargs)

        self.client.chat.completions.create = varying_response
        result = self.evaluate()
        self.assertEqual(result["gold_index"], 2)
        self.assertEqual(result["information_completeness"], .83)
        self.assertEqual(result["reason"], "Second option.")
        self.assertEqual(len(result["per_option"]), 2)
        self.assertIn("Other accepted option contents", self.requests[0]["messages"][1]["content"])

    def test_input_join_and_empty_reports_ignore_selected_answer(self):
        rows = {"state_1": self.row}
        for answer in [0, 1, None]:
            prediction = {"state_1": {"answer": answer, "confidence": .99, "evidence": ""}}
            self.assertEqual(judge.prepare_inputs(rows, prediction, "auto"), [(self.row, "")])
        self.evaluate(report="")
        with self.assertRaisesRegex(ValueError, "unknown"):
            judge.prepare_inputs(rows, {"other": {"report": "text"}}, "auto")
        with self.assertRaisesRegex(ValueError, "expected string"):
            judge.prepare_inputs(rows, {"state_1": {"answer": 0}}, "auto")
        for indices in [[], [-1], [3], [True], [0, 0], ["0"]]:
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                judge.validate_row({**self.row, "answer_idx": indices})

    def test_cli_aggregates_and_marks_partial_coverage(self):
        metadata = self.root / "metadata.jsonl"
        predictions = self.root / "predictions.jsonl"
        output = self.root / "results.json"
        metadata.write_text(dumps(self.row) + "\n" + dumps({**self.row, "question_id": "state_2"}) + "\n")
        predictions.write_text(dumps({"question_id": "state_1", "report": "The door opens.", "answer": 0}) + "\n")
        argv = ["--metadata", str(metadata), "--predictions", str(predictions), "--output", str(output)]
        with patch.object(judge, "judge_report") as call, contextlib.redirect_stdout(io.StringIO()):
            judge.main(argv + ["--dry-run"])
            call.assert_not_called()
            call.return_value = {"question_id": "state_1", "question_type": "state", **self.result}
            judge.main(argv)
        saved = read(output)
        self.assertEqual(saved["status"], "incomplete")
        self.assertEqual(saved["missing_predictions"], ["state_2"])
        self.assertEqual(saved["overall"]["score"], .92)
        self.assertEqual(saved["by_category"]["state"]["samples"], 1)
        self.assertEqual(len(saved["per_sample"]), 1)
        predictions.write_text(predictions.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            judge.load_by_id(predictions)


if __name__ == "__main__":
    unittest.main()
