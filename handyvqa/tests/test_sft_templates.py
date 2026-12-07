import copy
from pathlib import Path
import random
import subprocess
import sys
import unittest

import build_orchestrator_enhance_data as original
import build_orchestrator_enhance_data_summary as summary
from sft_templates import FIXED_REASONS, TASK_FOCUS, TOOL_TEMPLATES, tool_reasons
from task_data import atomic_text, dumps, loads
from test_distillation import Fixture


BUILDERS = (original, summary)


def without_rationales(samples):
    result = copy.deepcopy(samples)
    for sample in result:
        if "<tool>" in sample["output"]:
            sample["output"] = sample["output"].split("</think>", 1)[1]
        for pair in sample["history"]:
            # Histories share earlier pairs. Keep stripping idempotent.
            pair[0] = pair[0].split("</think>", 1)[-1]
    return result


class TemplateTests(unittest.TestCase):
    def test_twenty_distinct_choices_per_tool_and_short_sentences(self):
        for candidates in TOOL_TEMPLATES:
            self.assertEqual(len(candidates), 20)
            self.assertEqual(len(set(candidates)), 20)
            for text in candidates:
                self.assertLessEqual(len(text.split()), 25)
                self.assertNotIn(";", text)
                self.assertNotIn("<", text)
        for focus in TASK_FOCUS.values():
            for text in focus:
                self.assertLessEqual(len(text.split()), 25)

    def test_all_tasks_and_rounds_receive_their_focus(self):
        for task, focus in TASK_FOCUS.items():
            reasons = tool_reasons({"question_id": task + "_1", "question_type": task})
            for index, reason in enumerate(reasons):
                self.assertTrue(reason.endswith(focus[index]))
                self.assertTrue(any(reason == text + " " + focus[index] for text in TOOL_TEMPLATES[index]))
                for forbidden in ("anomaly", "severity", "ground truth", "accepted_indices"):
                    self.assertNotIn(forbidden, reason.lower())

    def test_seed_is_reproducible_and_does_not_change_global_rng(self):
        row = {"question_id": "state_0144", "question_type": "state"}
        before = random.getstate()
        a = tool_reasons(row, seed=42)
        self.assertEqual(a, tool_reasons(row, seed=42))
        self.assertNotEqual(a, tool_reasons(row, seed=43))
        self.assertEqual(before, random.getstate())

    def test_seed_range_can_select_every_candidate(self):
        row = {"question_id": "parts_1", "question_type": "parts"}
        choices = [tool_reasons(row, seed=seed) for seed in range(500)]
        for index in range(3):
            self.assertEqual(len({choice[index] for choice in choices}), 20)

    def test_selection_ignores_labels_and_future_evidence(self):
        row = {"question_id": "location_1", "question_type": "location"}
        changed = {**row, "answer_idx": [100], "options": ["PRIVATE"], "report": "PRIVATE",
                   "structured_state": "PRIVATE", "final_response": "PRIVATE", "track_path": "PRIVATE"}
        self.assertEqual(tool_reasons(row), tool_reasons(changed))

    def test_missing_and_unknown_task_types(self):
        self.assertEqual(tool_reasons({"question_id": "process_1"}),
                         tool_reasons({"question_id": "process_1", "question_type": "process"}))
        for task in ("unknown", [], {"bad": "value"}):
            self.assertTrue(tool_reasons({"question_id": "id", "question_type": task})[0].endswith(TASK_FOCUS["general"][0]))

    def test_fixed_mode_and_invalid_settings(self):
        for seed in (42, -1, 100):
            self.assertEqual(tool_reasons({}, template_mode="fixed", seed=seed), FIXED_REASONS)
        for options in ({"template_mode": "bad"}, {"seed": True}, {"seed": "42"}, {"seed": None}):
            with self.assertRaises(ValueError):
                tool_reasons({}, **options)


class TemplateBuilderTests(Fixture):
    def test_only_rationales_change_in_all_builders(self):
        for builder in BUILDERS:
            with self.subTest(builder=builder.__name__):
                fixed = builder.make_samples(self.entry, self.root, template_mode="fixed")
                varied = builder.make_samples(self.entry, self.root, seed=7)
                self.assertEqual(without_rationales(fixed), without_rationales(varied))
                self.assertEqual(varied[-1]["output"], self.report["final_response"])
                for index, reason in enumerate(FIXED_REASONS):
                    self.assertTrue(fixed[index]["output"].startswith("<think>" + reason + "</think>"))
                for sample in varied:
                    self.assertEqual(set(sample), {"system", "instruction", "input", "history", "output"})
                    for index, pair in enumerate(sample["history"]):
                        self.assertEqual(pair[0], varied[index]["output"])

    def test_builder_variants_share_choices_and_original_exports(self):
        reference = original.make_samples(self.entry, self.root, seed=17)
        for builder in BUILDERS:
            output = self.root / (builder.__name__ + ".jsonl")
            old_path = self.root / (builder.__name__ + "_full.jsonl")
            kwargs = {} if builder is original else {"original_output": old_path}
            result = builder.create_multi_round_dataset(self.input, output, seed=17, **kwargs)
            records = [loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([s["output"] for s in records], [s["output"] for s in reference])
            self.assertEqual(result["template_seed"], 17)
            self.assertEqual(result["template_mode"], "varied")
            if builder is not original:
                self.assertEqual([loads(line) for line in old_path.read_text().splitlines()], reference)

    def test_manifest_order_and_excluded_rows_do_not_change_choices(self):
        first_entry = dict(self.entry)
        second_id = "state_0002"
        self.entry = {**self.entry, "question_id": second_id}
        for key in ("obj_path", "segment_path", "track_path", "report_path"):
            self.entry[key] = str(self.root / (second_id + "_" + Path(self.entry[key]).name))
        for value in (self.first, self.second, self.report):
            value["question_id"] = second_id
        self.save()
        second_entry = dict(self.entry)
        excluded = {"status": "failed", "split": "train"}
        for builder in BUILDERS:
            results = []
            for index, entries in enumerate(([first_entry, second_entry], [second_entry, excluded, first_entry])):
                manifest = self.root / f"{builder.__name__}_{index}_input.jsonl"
                output = self.root / f"{builder.__name__}_{index}.jsonl"
                atomic_text(manifest, "".join(dumps(entry) + "\n" for entry in entries))
                builder.create_multi_round_dataset(manifest, output, seed=123)
                results.append([loads(line) for line in output.read_text().splitlines()])
            self.assertEqual(results[0][:4], results[1][4:])
            self.assertEqual(results[0][4:], results[1][:4])

    def test_all_cli_entries_forward_template_settings(self):
        for builder in BUILDERS:
            for mode in ("varied", "fixed"):
                output = self.root / f"{builder.__name__}_{mode}.jsonl"
                run = subprocess.run([sys.executable, builder.__file__, "-i", str(self.input), "-o", str(output),
                                      "--template-mode", mode, "--seed", "91"], text=True, capture_output=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(loads(run.stdout)["template_mode"], mode)
                self.assertEqual([loads(line) for line in output.read_text().splitlines()],
                                 builder.make_samples(self.entry, self.root, template_mode=mode, seed=91))

    def test_invalid_options_do_not_write_outputs(self):
        for builder in BUILDERS:
            with self.assertRaises(ValueError):
                builder.create_multi_round_dataset(self.input, self.output, seed="not-an-integer")
            self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
