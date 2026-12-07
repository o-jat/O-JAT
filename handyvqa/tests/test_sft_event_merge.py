"""Verify grouped clips, exact time sharing, unchanged builders, and full restoration."""
import copy
from pathlib import Path
import random
import unittest

import build_orchestrator_enhance_data as legacy
import importlib.util
if all(importlib.util.find_spec(name) is not None for name in
       ("build_orchestrator_enhance_data_compacted", "build_orchestrator_enhance_data_compacted_merge")):
    import build_orchestrator_enhance_data_compacted as previous
    import build_orchestrator_enhance_data_compacted_merge as merged
else:
    previous = merged = None
from sft_event_merge import (META, compact_observation, expand_observation, compact_samples,
                             transform_samples)
from sft_lossless import compact_samples as previous_compact
from task_data import atomic_text, dumps, file_hash, loads
from test_distillation import Fixture


def observation(count=120):
    events = []
    for index in range(count):
        start, end = (index % 12) * 2, (index % 12) * 2 + 2
        events.append({"start_frame": start, "end_frame": end, "change_type": "movement",
                       "description": "A card was flipped, changing which side is visible.", "object_idx": "0",
                       "start_time_seconds": start * 5 / 30, "start_source_frame": start * 5,
                       "end_time_seconds": end * 5 / 30, "end_source_frame": end * 5,
                       "instance": "card_1", "unrelated_detail": {"text": "Keep this unrelated information.", "value": None}})
    return {"state_changes": events, "identified_events": [], "structured_state": {"note": "unchanged"}}


class MergeCodecTests(unittest.TestCase):
    def check(self, value):
        before = dumps(value)
        result = compact_observation(value)
        self.assertEqual(dumps(expand_observation(result)), before)
        self.assertEqual(dumps(value), before)
        self.assertLessEqual(len(dumps(dumps(result)).encode()), len(dumps(before).encode()))
        return result

    def test_groups_share_exact_descriptions_and_axis(self):
        value = observation()
        encoded = self.check(value)
        self.assertIn(META, encoded)
        self.assertEqual(encoded[META]["frame_map"]["22"], {"source_frame": 110, "time_seconds": 3.6666666666666665})
        group = encoded["state_changes"]["groups"][0]
        self.assertEqual(len(encoded["state_changes"]["groups"]), 1)
        self.assertEqual(group["shared"]["description"], value["state_changes"][0]["description"])
        schema = encoded["state_changes"]["schemas"][group["schema"]]
        self.assertEqual(schema["clip_fields"], ["start_frame", "end_frame"])
        self.assertEqual(len(group["clips"]), 120)
        self.assertEqual(group["clips"][11], [11, 22, 24])

    def test_opposite_motion_objects_and_source_provenance_never_conflate(self):
        value = observation()
        for index, field, item in ((1, "description", "The card did not flip."),
                                   (2, "description", "The card may have flipped."),
                                   (3, "description", "The card flipped in the opposite direction."),
                                   (4, "instance", "card_2"), (5, "object_idx", "1")):
            value["state_changes"][index][field] = item
        encoded = self.check(value)
        self.assertEqual(len(encoded["state_changes"]["groups"]), 6)

    def test_repeated_occurrences_and_noncontiguous_intervals_keep_indices(self):
        value = observation()
        value["state_changes"][1]["description"] = "An intervening unrelated event."
        value["state_changes"][2] = copy.deepcopy(value["state_changes"][0])
        encoded = self.check(value)
        self.assertEqual(len(expand_observation(encoded)["state_changes"]), 120)
        self.assertEqual(encoded["state_changes"]["groups"][0]["clips"][:2], [[0, 0, 2], [2, 0, 2]])

    def test_conflicting_mapping_values_remain_inline(self):
        value = observation()
        value["state_changes"][1]["start_time_seconds"] = 999.0000000000001
        value["state_changes"][1]["start_source_frame"] = 101
        encoded = self.check(value)
        group = next(g for g in encoded["state_changes"]["groups"] if any(c[0] == 1 for c in g["clips"]))
        schema = encoded["state_changes"]["schemas"][group["schema"]]
        self.assertIn("start_time_seconds", schema["clip_fields"])
        self.assertIn("start_source_frame", schema["clip_fields"])

    def test_nonuniform_sampling_uses_exact_values_without_inference(self):
        value = observation()
        for event in value["state_changes"]:
            if event["end_frame"] == 24:
                event["end_source_frame"] = 119
                event["end_time_seconds"] = 119 / 29.97
        encoded = self.check(value)
        self.assertEqual(encoded[META]["frame_map"]["24"], {"source_frame": 119, "time_seconds": 119 / 29.97})

    def test_missing_null_unknown_and_typed_fields_stay_exact(self):
        value = observation()
        for index, item in enumerate((True, 1, 1.0, "1", None, -0.0, "  原文\n")):
            value["state_changes"][index]["unknown"] = item
        value["state_changes"][8].pop("start_time_seconds")
        value["state_changes"][9]["start_time_seconds"] = None
        value["state_changes"][10]["start_frame"] = 20.0
        value["state_changes"][11]["start_frame"] = True
        value["state_changes"][12] = dict(reversed(list(value["state_changes"][12].items())))
        value["extra"] = {"do_not_drop": ["anything", None]}
        self.check(value)

    def test_literal_values_and_reserved_looking_fields_stay_literal(self):
        value = observation()
        value["state_changes"].extend([True, None, "literal", [1, 2],
                                       {"repeat_of": 0, "overrides": {}},
                                       {"groups": [], "count": 1, "schema": 0, "clips": [1]}])
        self.check(value)

    def test_identified_events_share_axis_without_filtering(self):
        value = observation()
        value["identified_events"] = [{"analysis_frame_idx": 22, "analysis_source_frame": 110,
                                       "analysis_time_seconds": 110 / 30, "instance": "irrelevant_1",
                                       "interaction": {"description": "Unrelated contact is visible. " * 10}} for _ in range(30)]
        encoded = self.check(value)
        self.assertIsInstance(encoded["identified_events"], dict)
        self.assertIn("irrelevant_1", dumps(encoded))

    def test_tiny_or_unique_data_can_remain_uncompressed(self):
        for count in (0, 1):
            self.assertEqual(self.check(observation(count)), observation(count))

    def test_missing_duplicate_and_invalid_indices_fail(self):
        valid = compact_observation(observation())
        for bad_index in (True, -1, 120, 0):
            value = copy.deepcopy(valid)
            value["state_changes"]["groups"][0]["clips"][1][0] = bad_index
            with self.assertRaises(ValueError):
                expand_observation(value)
        value = copy.deepcopy(valid)
        value["state_changes"]["groups"][0]["clips"].pop()
        with self.assertRaisesRegex(ValueError, "missing event"):
            expand_observation(value)

    def test_invalid_schema_and_missing_coordinates_fail(self):
        valid = compact_observation(observation())
        value = copy.deepcopy(valid)
        value[META]["frame_map"].pop("22")
        with self.assertRaisesRegex(ValueError, "missing frame"):
            expand_observation(value)
        value = copy.deepcopy(valid)
        value["state_changes"]["schemas"][0]["mapped_fields"]["description"] = ["start_frame", "time_seconds"]
        with self.assertRaises(ValueError):
            expand_observation(value)
        value = copy.deepcopy(valid)
        value["state_changes"]["count"] = 1000000000
        with self.assertRaises(ValueError):
            expand_observation(value)

    def test_randomized_exact_roundtrip(self):
        rng = random.Random(251)
        for _ in range(70):
            value = observation(rng.randrange(150))
            for event in value["state_changes"]:
                if rng.random() < .3:
                    event["description"] += str(rng.randrange(8))
                if rng.random() < .1:
                    event["start_time_seconds"] = rng.random()
                if rng.random() < .1:
                    event.pop("end_source_frame")
            rng.shuffle(value["state_changes"])
            self.check(value)


@unittest.skipIf(merged is None, "The compacted builders were retired; codec tests remain active")
class MergeBuilderTests(Fixture):
    def setUp(self):
        super().setUp()
        value = observation()
        for field in ("state_changes", "identified_events"):
            self.second[field] = copy.deepcopy(value[field])
            self.report[field] = copy.deepcopy(value[field])
        self.save()

    def test_complete_sft_roundtrip_and_only_track_observation_changes(self):
        old = legacy.make_samples(self.entry, self.root)
        result = merged.make_samples(self.entry, self.root)
        self.assertEqual(result[:3], old[:3])
        for key in ("system", "instruction", "input", "output"):
            self.assertEqual(result[-1][key], old[-1][key])
        self.assertEqual(set(result[-1]), {"system", "instruction", "input", "output", "history"})
        self.assertEqual(dumps(transform_samples(result, restore=True)), dumps(old))
        self.assertLessEqual(len(dumps(result).encode()), len(dumps(previous_compact(old)).encode()))

    def test_cli_functions_write_both_versions_and_restore_without_sources(self):
        original, restored = self.root / "original.jsonl", self.root / "restored.jsonl"
        watched = [self.input, Path(legacy.__file__), Path(previous.__file__)]
        watched += [Path(self.entry[k]) for k in ("obj_path", "segment_path", "track_path", "report_path")]
        before = {p: file_hash(p) for p in watched}
        summary = merged.create_multi_round_dataset(self.input, self.output, original_output=original)
        self.assertTrue(summary["roundtrip_verified"])
        self.assertLess(summary["compact_bytes"], summary["original_bytes"])
        baseline = self.root / "baseline.jsonl"
        legacy.create_multi_round_dataset(self.input, baseline)
        self.assertEqual(original.read_bytes(), baseline.read_bytes())
        self.assertEqual(before, {p: file_hash(p) for p in watched})
        Path(self.entry["track_path"]).unlink()
        merged.restore_dataset(self.output, restored)
        self.assertEqual(restored.read_bytes(), baseline.read_bytes())

    def test_restore_accepts_previous_compacted_format(self):
        previous.create_multi_round_dataset(self.input, self.output)
        restored, baseline = self.root / "restored.jsonl", self.root / "baseline.jsonl"
        merged.restore_dataset(self.output, restored)
        legacy.create_multi_round_dataset(self.input, baseline)
        self.assertEqual(restored.read_bytes(), baseline.read_bytes())

    def test_existing_outputs_and_alias_paths_fail(self):
        atomic_text(self.output, "user output")
        with self.assertRaises(FileExistsError):
            merged.create_multi_round_dataset(self.input, self.output)
        self.assertEqual(self.output.read_text(), "user output")
        with self.assertRaises(ValueError):
            merged.create_multi_round_dataset(self.input, self.root / "new.jsonl", original_output=self.input)

    def test_bad_bundle_fails_before_writing(self):
        self.report["state_changes"] = []
        self.save()
        original = self.root / "original.jsonl"
        with self.assertRaises(ValueError):
            merged.create_multi_round_dataset(self.input, self.output, original_output=original)
        self.assertFalse(self.output.exists())
        self.assertFalse(original.exists())

    def test_legacy_filter_and_duplicate_manifest_rules_stay_active(self):
        atomic_text(self.input, (dumps(self.entry) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            merged.create_multi_round_dataset(self.input, self.output)
        atomic_text(self.input, dumps({**self.entry, "status": "failed"}) + "\n")
        with self.assertRaisesRegex(ValueError, "No accepted"):
            merged.create_multi_round_dataset(self.input, self.output)


if __name__ == "__main__":
    unittest.main()
