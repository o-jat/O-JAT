"""Prove exact restoration, including irrelevant evidence and repeated occurrences."""
import copy
from pathlib import Path
import random
import tempfile
import unittest

import build_orchestrator_enhance_data as legacy
import importlib.util
if importlib.util.find_spec("build_orchestrator_enhance_data_compacted") is not None:
    import build_orchestrator_enhance_data_compacted as compact
else:
    compact = None
from sft_lossless import ENCODING, RULE, compact_events, compact_samples, expand_events, transform_samples
from task_data import atomic_text, dumps, file_hash, loads, read
from test_distillation import Fixture


def events(count=30):
    return [{"start_frame": i * 10, "end_frame": (i + 1) * 10,
             "change_type": "movement", "description": "The unrelated background curtain moves slightly to the left. " * 4,
             "object_idx": "0", "instance": "background_2", "unknown_field": {"certainty": "may", "null": None}}
            for i in range(count)]


class CodecTests(unittest.TestCase):
    def assert_roundtrip(self, value):
        before = dumps(value)
        encoded = compact_events(value)
        self.assertEqual(dumps(expand_events(encoded)), before)
        self.assertEqual(dumps(value), before)
        self.assertLessEqual(len(dumps(encoded).encode()), len(before.encode()))
        return encoded

    def test_repeated_content_preserves_each_occurrence(self):
        value = events()
        encoded = self.assert_roundtrip(value)
        self.assertEqual(encoded["encoding"], ENCODING)
        self.assertEqual(len(encoded["events"]), len(value))
        self.assertEqual(encoded["events"][1]["repeat_of"], 0)
        self.assertEqual(encoded["events"][1]["overrides"], {"start_frame": 10, "end_frame": 20})

    def test_exact_duplicates_preserve_multiplicity(self):
        value = [events(1)[0]] * 30
        encoded = self.assert_roundtrip(value)
        self.assertEqual(encoded["events"][1]["overrides"], {})
        self.assertEqual(len(expand_events(encoded)), 30)

    def test_different_objects_opposite_directions_and_wording_stay_distinct(self):
        value = events()
        for index, key, data in ((1, "instance", "foreground_2"), (2, "object_idx", "1"),
                                 (3, "description", "The object moves right."),
                                 (4, "description", "The object may move left."),
                                 (5, "description", "The object moves left.  ")):
            value[index][key] = data
        encoded = self.assert_roundtrip(value)
        for index in range(1, 6):
            self.assertEqual(encoded["events"][index], value[index])

    def test_noncontiguous_repetitions_keep_order_and_time_gaps(self):
        value = events()
        value[1]["description"] = "A different event occurs between these observations."
        value[2]["start_frame"], value[2]["end_frame"] = 1000, 1001
        encoded = self.assert_roundtrip(value)
        self.assertEqual(encoded["events"][2]["repeat_of"], 0)
        self.assertEqual(expand_events(encoded)[2]["start_frame"], 1000)

    def test_types_null_missing_fields_whitespace_and_unknown_metadata(self):
        value = events(50)
        for i, v in enumerate((1, 1.0, True, "1", None, " line\n原文 ", {"x": [None, 0.0]})):
            value[i]["unknown_field"] = v
        value[8].pop("unknown_field")
        value[9]["start_time_seconds"] = -0.0
        value[10]["start_time_seconds"] = 0.0
        value[11] = dict(reversed(list(value[11].items())))
        self.assert_roundtrip(value)

    def test_literal_reference_shaped_source_record_remains_literal(self):
        value = events() + [{"repeat_of": 0, "overrides": {"start_frame": 90}}]
        self.assertIsInstance(self.assert_roundtrip(value), list)

    def test_short_or_unique_inputs_do_not_expand(self):
        for value in ([], [{}], [1, True, None], events(1), [{"description": f"unique {i}"} for i in range(50)]):
            self.assertIsInstance(self.assert_roundtrip(value), list)

    def test_bad_references_fail(self):
        for index, overrides in ((True, {}), (-1, {}), (1, {}), (500, {}),
                                  (0, {"description": "changed"}), (0, {"end_time_seconds": 2})):
            value = {"encoding": ENCODING, "reference_rule": RULE,
                     "events": [events(1)[0], {"repeat_of": index, "overrides": overrides}]}
            with self.subTest(index=index, overrides=overrides), self.assertRaises(ValueError):
                expand_events(value)

    def test_randomized_roundtrip(self):
        rng = random.Random(4821)
        templates = events(8)
        for i, event in enumerate(templates):
            event["description"] += f"variant {i}"
        for _ in range(100):
            value = []
            for i in range(rng.randrange(100)):
                event = copy.deepcopy(rng.choice(templates))
                event.update(start_frame=rng.randrange(1000), end_frame=rng.randrange(1000))
                value.append(event)
            self.assert_roundtrip(value)


@unittest.skipIf(compact is None, "The compacted builder was retired; codec tests remain active")
class LosslessBuilderTests(Fixture):
    def setUp(self):
        super().setUp()
        self.second["state_changes"] = events()
        self.second["identified_events"] = [
            {"instance": "unrelated_3", "object_idx": "2", "interaction": {"note": "An unrelated object remains visible. " * 5}}
        ] * 20
        self.report["state_changes"] = copy.deepcopy(self.second["state_changes"])
        self.report["identified_events"] = copy.deepcopy(self.second["identified_events"])
        self.save()

    def test_only_track_information_changes_and_everything_restores(self):
        original = legacy.make_samples(self.entry, self.root)
        changed = compact.make_samples(self.entry, self.root)
        self.assertEqual(changed[:3], original[:3])
        self.assertEqual(changed[3]["history"][:2], original[3]["history"][:2])
        for a, b in zip(original, changed):
            self.assertEqual(set(b), {"system", "instruction", "input", "history", "output"})
            for key in ("system", "instruction", "input", "output"):
                self.assertEqual(a[key], b[key])
        self.assertEqual(dumps(transform_samples(changed, restore=True)), dumps(original))
        self.assertIn("unrelated background curtain", dumps(changed))
        self.assertEqual(changed[3]["output"], self.report["final_response"])

    def test_both_exports_match_legacy_and_restore_without_stage_files(self):
        original_path, restored_path = self.root / "old.jsonl", self.root / "restored.jsonl"
        watched = [Path(self.entry[key]) for key in ("obj_path", "segment_path", "track_path", "report_path")]
        watched += [self.input, Path(legacy.__file__)]
        before = {path: file_hash(path) for path in watched}
        result = compact.create_multi_round_dataset(self.input, self.output, original_output=original_path)
        reference = self.root / "legacy_reference.jsonl"
        legacy.create_multi_round_dataset(self.input, reference)
        self.assertEqual(original_path.read_bytes(), reference.read_bytes())
        self.assertTrue(result["roundtrip_verified"])
        self.assertEqual(result["changed_samples"], 1)
        self.assertLess(result["compact_bytes"], result["original_bytes"])
        self.assertEqual(before, {path: file_hash(path) for path in watched})
        # Restore has no dependency on source stages, the video, or the manifest.
        Path(self.entry["track_path"]).unlink()
        compact.restore_dataset(self.output, restored_path)
        self.assertEqual(restored_path.read_bytes(), original_path.read_bytes())

    def test_invalid_bundle_does_not_create_either_export(self):
        self.report["state_changes"] = []
        self.save()
        original = self.root / "old.jsonl"
        with self.assertRaises(ValueError):
            compact.create_multi_round_dataset(self.input, self.output, original_output=original)
        self.assertFalse(self.output.exists())
        self.assertFalse(original.exists())

    def test_existing_original_or_compact_outputs_are_not_overwritten(self):
        original = self.root / "old.jsonl"
        atomic_text(original, "user content")
        with self.assertRaises(FileExistsError):
            compact.create_multi_round_dataset(self.input, self.output, original_output=original)
        self.assertFalse(self.output.exists())
        self.assertEqual(original.read_text(), "user content")
        atomic_text(self.output, "compact user content")
        with self.assertRaises(FileExistsError):
            compact.create_multi_round_dataset(self.input, self.output)
        self.assertEqual(self.output.read_text(), "compact user content")

    def test_output_paths_must_differ(self):
        with self.assertRaises(ValueError):
            compact.create_multi_round_dataset(self.input, self.output, original_output=self.output)

    def test_legacy_exclusion_rules_and_duplicate_checks_remain(self):
        atomic_text(self.input, (dumps(self.entry) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compact.create_multi_round_dataset(self.input, self.output)
        atomic_text(self.input, dumps({**self.entry, "status": "failed"}) + "\n")
        with self.assertRaisesRegex(ValueError, "No accepted"):
            compact.create_multi_round_dataset(self.input, self.output)


if __name__ == "__main__":
    unittest.main()
