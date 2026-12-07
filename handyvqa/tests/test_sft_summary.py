"""Check intentional detail removal without changes to targets or source data."""
import copy
from pathlib import Path
import unittest

import build_orchestrator_enhance_data as legacy
import build_orchestrator_enhance_data_summary as summary
from task_data import atomic_text, dumps, loads, file_hash
from test_distillation import Fixture, STATE


class DescriptionTests(unittest.TestCase):
    def test_static_observation_does_not_invent_transition(self):
        result = summary.overall_description(STATE)
        self.assertEqual(result["transition_status"], "none")
        self.assertIn("Observation: face up.", result["overall_description"])
        self.assertNotIn("Before:", result["overall_description"])
        self.assertNotIn("After:", result["overall_description"])
        self.assertNotIn("Overall change:", result["overall_description"])

    def test_partial_transition_retains_uncertainty_and_missing_endpoint(self):
        state = {**STATE, "transition_status": "partial", "motion_or_interaction": "may rotate left",
                 "state_before": "face up", "state_change": "possibly turning"}
        result = summary.overall_description(state)
        self.assertEqual(result["transition_status"], "partial")
        self.assertIn("may rotate left", result["overall_description"])
        self.assertIn("possibly turning", result["overall_description"])
        self.assertNotIn("After:", result["overall_description"])

    def test_explicit_transition_retains_before_after_and_change(self):
        state = {**STATE, "transition_status": "explicit", "state_before": "left side visible",
                 "state_after": "right side visible", "state_change": "turns right"}
        result = summary.overall_description(state)["overall_description"]
        self.assertIn("Before: left side visible.", result)
        self.assertIn("After: right side visible.", result)
        self.assertIn("Overall change: turns right.", result)

    def test_invalid_structured_state_is_not_silently_summarized(self):
        with self.assertRaises(ValueError):
            summary.overall_description({**STATE, "transition_status": "explicit"})

    def test_state_content_is_in_summary_without_duplicate_structured_state(self):
        states = [STATE,
                  {**STATE, "transition_status": "partial", "motion_or_interaction": " may rotate left ",
                   "state_change": "possibly turning"},
                  {**STATE, "transition_status": "explicit", "state_before": "left side visible",
                   "state_after": "right side visible", "state_change": "turns right"}]
        for state in states:
            with self.subTest(status=state["transition_status"]):
                before = dumps(state)
                result = summary.overall_description(state)
                self.assertEqual(set(result), {"overall_description", "transition_status"})
                self.assertEqual(result["transition_status"], state["transition_status"])
                for field, value in state.items():
                    if field != "transition_status" and value is not None:
                        self.assertIn(value.strip(), result["overall_description"])
                self.assertEqual(dumps(state), before)


class SummaryBuilderTests(Fixture):
    def test_input_and_output_aliases_are_rejected(self):
        for output, original in ((self.input, None), (self.output, self.input),
                                  (self.output, self.output)):
            with self.assertRaisesRegex(ValueError, "paths must differ"):
                summary.create_multi_round_dataset(self.input, output, original_output=original)
        self.assertFalse(self.output.exists())

    def setUp(self):
        super().setUp()
        self.second["state_changes"] = [{"start_frame": i, "end_frame": i + 1,
                                          "description": "DETAIL_ONLY_UNRELATED"} for i in range(100)]
        self.second["identified_events"] = [{"description": "INTERACTION_DETAIL_ONLY"}]
        self.report["state_changes"] = copy.deepcopy(self.second["state_changes"])
        self.report["identified_events"] = copy.deepcopy(self.second["identified_events"])
        self.save()

    def test_only_track_information_changes(self):
        old = legacy.make_samples(self.entry, self.root)
        new = summary.make_samples(self.entry, self.root)
        self.assertEqual(old[:3], new[:3])
        self.assertEqual(old[-1]["history"][:2], new[-1]["history"][:2])
        self.assertEqual(old[-1]["history"][2][0], new[-1]["history"][2][0])
        for key in ("system", "instruction", "input", "output"):
            self.assertEqual(old[-1][key], new[-1][key])
        info = new[-1]["history"][2][1]
        for term in ("start_frame", "end_frame", "DETAIL_ONLY", "state_changes", "identified_events"):
            self.assertNotIn(term, info)
        parsed = loads(info[len("<information>"):-len("</information>")])
        self.assertEqual(set(parsed), {"overall_description", "transition_status"})
        self.assertNotIn("structured_state", parsed)
        self.assertNotIn(self.report["report"], info)
        self.assertEqual(set(new[-1]), {"system", "instruction", "input", "history", "output"})

    def test_export_is_marked_lossy_and_sources_remain_unchanged(self):
        watched = [self.input, Path(legacy.__file__)]
        watched += [Path(self.entry[key]) for key in ("obj_path", "segment_path", "track_path", "report_path")]
        before = {p: file_hash(p) for p in watched}
        original = self.root / "original.jsonl"
        result = summary.create_multi_round_dataset(self.input, self.output, original_output=original)
        self.assertFalse(result["lossless"])
        self.assertEqual(result["removed_state_change_records"], 100)
        self.assertEqual(result["removed_interaction_records"], 1)
        self.assertLess(result["summary_bytes"], result["original_bytes"])
        baseline = self.root / "baseline.jsonl"
        legacy.create_multi_round_dataset(self.input, baseline)
        self.assertEqual(original.read_bytes(), baseline.read_bytes())
        self.assertEqual(before, {p: file_hash(p) for p in watched})

    def test_existing_outputs_are_not_overwritten(self):
        atomic_text(self.output, "user data")
        with self.assertRaises(FileExistsError):
            summary.create_multi_round_dataset(self.input, self.output)
        self.assertEqual(self.output.read_text(), "user data")

    def test_invalid_bundle_fails_before_export(self):
        self.report["state_changes"] = []
        self.save()
        with self.assertRaises(ValueError):
            summary.create_multi_round_dataset(self.input, self.output)
        self.assertFalse(self.output.exists())

    def test_duplicates_and_unaccepted_samples_use_legacy_rules(self):
        atomic_text(self.input, (dumps(self.entry) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summary.create_multi_round_dataset(self.input, self.output)
        atomic_text(self.input, dumps({**self.entry, "status": "failed"}) + "\n")
        with self.assertRaisesRegex(ValueError, "No accepted"):
            summary.create_multi_round_dataset(self.input, self.output)


if __name__ == "__main__":
    unittest.main()
