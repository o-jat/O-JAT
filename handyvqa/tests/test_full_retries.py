"""Offline full-retry integration tests. No model weights or network calls."""
import copy
import os
from pathlib import Path
import types
import sys
from unittest.mock import patch

import build_orchestrator_enhance_data as builder
import distill_handyvqa as runner
import task_resume
import task_runtime
import task_judge
from task_data import atomic_text, dumps, loads, read, write
from task_prompts import SYSTEM_PROMPT
from test_distillation import Fixture, GROUNDING, STATE, FINAL, response


class FullRetryTests(Fixture):
    def setUp(self):
        super().setUp()
        self.output_root = self.root / "run"
        self.cfg = {"paths": {}, "datasets": {"custom": {}}, "vlm": {},
                    "distillation": {"api": "responses", "max_output_tokens": 1000,
                                     "sample_interval": 2, "min_confidence": 0.6,
                                     "tracking_frame_stride": 5, "max_full_retries": 2}}
        self.answers = [1, 1, 0]
        self.scores = [0.4, 0.5, 0.6]
        self.judge_calls = []
        self.confidence = 0.9
        self.native_calls, self.api_calls = [], []
        self.fail_once = None
        self.native_module = types.SimpleNamespace(_select_narrate_frames=lambda path, max_frames=8: [],
                                                  SEGMENT_ROOT="original-1", TRACK_ROOT="original-2", ORCHESTRATOR_ROOT="original-3")
        cv2_module = types.SimpleNamespace(CAP_PROP_FPS=5, VideoCapture=lambda path:
                            types.SimpleNamespace(get=lambda prop: 30, release=lambda: None))
        for mock in (patch.dict("sys.modules", {"pipeline": self.native_module, "cv2": cv2_module}),
                     patch.dict(os.environ, {"OVAD_VLM_MODEL": "mock-teacher", "OVAD_VLM_BASE_URL": ""}),
                     patch.object(runner, "ask", self.ask),
                     patch.object(runner, "judge_report", self.judge),
                     patch.object(runner, "make_pipeline", self.make_pipeline)):
            mock.start()
            self.addCleanup(mock.stop)
        self.native = self.make_native(self.output_root)

    def make_pipeline(self, cfg, output, config_path, work, verbose):
        self.assertEqual(Path(config_path), output / "runtime.yaml")
        self.assertEqual(Path(work), output / "work")
        runtime = read_yaml(config_path)
        self.assertEqual(runtime["paths"]["outdir"], str(work / "_pred_out"))
        return self.make_native(output)

    def make_native(self, output):
        owner = self
        class Native:
            adapter = types.SimpleNamespace()
            verbose = False
            _sam3_segmenter = None
            _segment_mod = None

            def segment_object_grounding(inner, video, metadata):
                context = read(os.environ["OVAD_TASK_CONTEXT"])
                attempt = context.get("attempt_index", 0)
                owner.native_calls.append((attempt, "segment"))
                owner.assertEqual(owner.native_module.SEGMENT_ROOT, output / "segment")
                # A loaded model may be shared, but this computation runs again.
                if inner._sam3_segmenter is None:
                    inner._sam3_segmenter = object()
                owner.ask("Identify visible objects.", [], name="recognition")
                owner.ask("Describe the scene.", [], name="narrate")
                frames = output / "fresh_frames"
                for index in range(12):
                    atomic_text(frames / f"{index:07d}.jpg", f"attempt {attempt}, frame {index}")
                mask_dir = output / "segment" / (owner.row["question_id"] + "_mask")
                mask = mask_dir / "0000000.png"
                atomic_text(mask, f"new mask for attempt {attempt}")
                write(mask_dir / "obj.json", ["card"])
                return str(frames), str(mask), True, list(range(12)), "A hand holds a card.", 4, 0

            def track_tracking(inner, *args, **kwargs):
                context = read(os.environ["OVAD_TASK_CONTEXT"])
                attempt = context.get("attempt_index", 0)
                owner.native_calls.append((attempt, "track"))
                owner.assertEqual(owner.native_module.TRACK_ROOT, output / "track")
                owner.assertIn(str(output / "work"), args[1])
                owner.ask("Inspect the tracked objects.", [], name="tracking")
                directory = output / "fresh_predictions"
                write(directory / "instance.json", {"obj_info": {"0": {"desc": f"card, attempt {attempt}"}},
                                                     "state_change_events": []})
                return owner.row["question_id"], str(directory), "", "", True
        return Native()

    def ask(self, prompt, images=(), *, private=False, name=""):
        context = read(os.environ["OVAD_TASK_CONTEXT"])
        attempt = context.get("attempt_index", 0)
        stage = os.environ["OVAD_TASK_STAGE"]
        if self.fail_once == (attempt, name):
            self.fail_once = None
            raise RuntimeError("Synthetic interruption")
        values = {"recognition": ["card"], "narrate": {"narrate": "A hand holds a card.", "fps": 4},
                  "tracking": "yes", "grounding": GROUNDING, "state": STATE,
                  "report_draft": {**FINAL, "answer": self.answers[attempt], "confidence": self.confidence}}
        self.assertNotIn("previous_answer", prompt)
        self.assertNotEqual(name, "report_correction")
        def create(**kwargs):
            self.api_calls.append((attempt, stage, name, kwargs))
            return types.SimpleNamespace(output_text=response(values[name]))
        client = types.SimpleNamespace(responses=types.SimpleNamespace(create=create))
        return task_runtime.ask(prompt, images, client=client, private=private, name=name)

    def run_sample(self):
        return runner.distill_one(self.native, self.row, self.cfg, self.output_root, "fixture-run")

    def judge(self, row, report, cfg, sample_dir):
        attempt = report.get("attempt_index", 0)
        def create(**kwargs):
            self.judge_calls.append((attempt, kwargs))
            return types.SimpleNamespace(output_text=dumps({"score": self.scores[attempt], "reason": "Partial report support."}))
        return task_judge.judge_report(row, report, cfg, sample_dir,
            client=types.SimpleNamespace(responses=types.SimpleNamespace(create=create)))

    def test_two_full_retries_and_each_stage_gets_hint(self):
        entry = self.run_sample()
        self.assertEqual(entry["status"], "accepted")
        self.assertEqual(entry["attempt_index"], 2)
        self.assertEqual(self.native_calls, [(i, stage) for i in range(3) for stage in ("segment", "track")])
        self.assertEqual(len(self.api_calls), 18)
        for attempt, stage, name, request in self.api_calls:
            text = dumps(request["input"])
            self.assertEqual("accepted_indices" in text, attempt > 0 or stage == "track")
            if attempt > 0:
                self.assertIn('"accepted_options"', text.replace('\\"', '"'))
            self.assertEqual(request["input"][0]["content"], SYSTEM_PROMPT)
        reports = [read(self.output_root / "orchestrator/state_0001_report.json")]
        reports += [read(self.output_root / f"corrective_retries/state_0001/attempt_{i}/orchestrator/state_0001_report.json") for i in (1, 2)]
        self.assertEqual([r["answer"] for r in reports], [1, 1, 0])
        self.assertEqual([r["corrected"] for r in reports], [False, True, True])
        self.assertEqual(len({r["run_signature"] for r in reports}), 3)
        self.assertEqual(self.native_module.SEGMENT_ROOT, "original-1")
        self.assertEqual(self.native_module.TRACK_ROOT, "original-2")
        self.assertEqual(self.native_module.ORCHESTRATOR_ROOT, "original-3")
        archive = runner.collect_responses(self.output_root)
        self.assertEqual(len(archive), 18)
        self.assertEqual({r["attempt_index"] for r in archive}, {0, 1, 2})
        for record in archive:
            self.assertNotIn("accepted_indices", dumps(record["instruction"]))
        atomic_text(self.input, dumps(entry) + "\n")
        self.assertEqual(builder.create_multi_round_dataset(self.input, self.output)["sft_samples"], 4)
        samples = [loads(line) for line in self.output.read_text().splitlines()]
        self.assertEqual(samples[-1]["output"], reports[-1]["final_response"])
        self.assertNotIn("accepted_indices", dumps(samples))
        self.assertTrue(all("attempt_2" in entry[key] for key in ("obj_path", "segment_path", "track_path", "report_path")))
        audit = read(self.output_root / "samples/state_0001/corrective_summary.json")
        self.assertEqual(audit["selected_entry"], entry)
        self.assertFalse(audit["retry_pending"])
        original_counts = len(self.api_calls), len(self.native_calls)
        self.assertEqual(self.run_sample(), entry)
        self.assertEqual((len(self.api_calls), len(self.native_calls)), original_counts)
        self.assertEqual([i for i, _ in self.judge_calls], [0, 1])

    def test_three_wrong_answers_stop_and_stay_excluded_on_resume(self):
        self.answers = [1, 1, 1]
        entry = self.run_sample()
        self.assertEqual(entry["status"], "review_required")
        self.assertEqual(entry["attempt_index"], 2)
        count = len(self.api_calls)
        self.assertEqual(self.run_sample(), entry)
        self.assertEqual(len(self.api_calls), count)
        self.assertFalse((self.output_root / "corrective_retries/state_0001/attempt_3").exists())
        self.assertEqual(entry["skip_reason"], "incorrect_after_max_corrective_retries")
        self.assertEqual([i for i, _ in self.judge_calls], [0, 1, 2])
        atomic_text(self.input, dumps(entry) + "\n")
        with self.assertRaisesRegex(ValueError, "No accepted"):
            builder.create_multi_round_dataset(self.input, self.output)

    def test_correct_initial_answer_does_not_retry(self):
        self.answers = [0]
        entry = self.run_sample()
        self.assertEqual(entry["status"], "accepted")
        self.assertEqual(entry["attempt_index"], 0)
        self.assertFalse(read(entry["report_path"])["corrected"])
        self.assertFalse((self.output_root / "corrective_retries").exists())
        self.assertEqual(self.judge_calls, [])

    def test_empty_corrective_segmentation_does_not_skip_second_retry(self):
        original = runner._distill_attempt
        def fail_first(*args, **kwargs):
            if kwargs.get('attempt') == 1:
                raise ValueError('empty_segmentation: test fixture')
            return original(*args, **kwargs)
        with patch.object(runner, '_distill_attempt', side_effect=fail_first):
            entry = self.run_sample()
        self.assertEqual(entry['status'], 'accepted')
        self.assertEqual(entry['attempt_index'], 2)
        audit = read(self.output_root / 'samples/state_0001/corrective_summary.json')
        self.assertEqual([a['attempt_index'] for a in audit['attempts']], [0, 2])
        self.assertEqual(audit['execution_failures'][0]['attempt_index'], 1)

    def test_both_corrective_segmentation_failures_preserve_initial_report(self):
        original = runner._distill_attempt
        def fail_corrections(*args, **kwargs):
            if kwargs.get('attempt'):
                raise ValueError('missing_relevant_entities: test fixture')
            return original(*args, **kwargs)
        with patch.object(runner, '_distill_attempt', side_effect=fail_corrections):
            entry = self.run_sample()
        self.assertEqual(entry['status'], 'review_required')
        self.assertEqual(entry['attempt_index'], 0)
        self.assertEqual(entry['skip_reason'], 'corrective_segment_failed_after_retry_budget')
        audit = read(self.output_root / 'samples/state_0001/corrective_summary.json')
        self.assertEqual(len(audit['execution_failures']), 2)
        self.assertFalse(audit['retry_pending'])

    def test_success_on_first_retry_stops_early(self):
        self.answers = [1, 0]
        entry = self.run_sample()
        self.assertEqual(entry["attempt_index"], 1)
        self.assertEqual(entry["status"], "accepted")
        self.assertEqual(len(self.native_calls), 4)

    def test_correct_but_low_confidence_passes_without_judge(self):
        self.answers = [0]
        self.confidence = 0.2
        entry = self.run_sample()
        self.assertEqual(entry["status"], "accepted")
        self.assertEqual(entry["attempt_index"], 0)
        self.assertFalse((self.output_root / "corrective_retries").exists())
        self.assertEqual(self.judge_calls, [])
        self.assertEqual(len(builder.make_samples(entry, self.output_root)), 4)

    def test_high_score_reuses_first_two_stages_then_second_retry_is_full(self):
        self.scores = [0.9, 0.99, 0.8]
        entry = self.run_sample()
        self.assertEqual(entry["status"], "accepted")
        self.assertEqual(entry["attempt_index"], 2)
        self.assertEqual(self.native_calls, [(0, "segment"), (0, "track"), (2, "segment"), (2, "track")])
        self.assertEqual([name for attempt, _, name, _ in self.api_calls if attempt == 1], ["report_draft"])
        self.assertTrue(read(self.output_root / "corrective_retries/state_0001/attempt_1/orchestrator/state_0001_report.json")["corrected"])
        reused = self.output_root / "corrective_retries/state_0001/attempt_1"
        for stage in ("segment", "track"):
            old = read(self.output_root / stage / "state_0001.json")
            new = read(reused / stage / "state_0001.json")
            self.assertEqual(new.pop("reused_from")["run_signature"], old.pop("run_signature"))
            new.pop("run_signature")
            self.assertEqual(old, new)
        self.assertEqual(read(reused / "orchestrator/state_0001_report.json")["retry_mode"], "report_only")
        before = len(self.api_calls), len(self.judge_calls), len(self.native_calls)
        self.assertEqual(self.run_sample(), entry)
        self.assertEqual((len(self.api_calls), len(self.judge_calls), len(self.native_calls)), before)

    def test_partial_retry_success_exports_reused_evidence(self):
        self.answers = [1, 0]
        self.scores = [0.71]
        entry = self.run_sample()
        self.assertEqual(entry["attempt_index"], 1)
        self.assertEqual(self.native_calls, [(0, "segment"), (0, "track")])
        samples = builder.make_samples(entry, self.output_root)
        self.assertEqual(len(samples), 4)
        observation = loads(samples[-1]["history"][2][1][len("<information>"):-len("</information>")])
        initial = read(self.output_root / "track/state_0001.json")
        self.assertEqual(observation, {key: initial[key] for key in ("state_changes", "identified_events", "structured_state")})
        self.assertNotIn("judge", dumps(samples))
        self.assertEqual([attempt for attempt, _ in self.judge_calls], [0])

    def test_exact_threshold_requires_full_retry(self):
        self.answers = [1, 0]
        self.scores = [0.7]
        self.run_sample()
        self.assertIn((1, "segment"), self.native_calls)
        self.assertIn((1, "track"), self.native_calls)

    def test_all_wrong_keeps_highest_scoring_not_last_attempt(self):
        self.answers = [1, 1, 1]
        self.scores = [0.85, 0.95, 0.2]
        entry = self.run_sample()
        self.assertEqual(entry["attempt_index"], 1)
        self.assertEqual(entry["judge_score"], 0.95)
        self.assertEqual(entry["status"], "review_required")
        self.assertEqual(entry["skip_reason"], "incorrect_after_max_corrective_retries")
        audit = read(self.output_root / "samples/state_0001/corrective_summary.json")
        self.assertEqual(len(audit["attempts"]), 3)
        self.assertEqual(audit["selected_attempt"], 1)
        self.assertEqual(read(entry["report_path"])["answer"], 1)
        self.assertIn((2, "track"), self.native_calls)
        self.assertEqual(self.run_sample(), entry)

    def test_tied_scores_keep_earliest_attempt(self):
        self.answers = [1, 1, 1]
        self.scores = [0.8, 0.8, 0.8]
        self.assertEqual(self.run_sample()["attempt_index"], 0)

    def test_partial_retry_resumes_after_interruption(self):
        self.scores = [0.9, 0.8, 0.7]
        self.fail_once = (1, "report_draft")
        with self.assertRaisesRegex(RuntimeError, "Synthetic interruption"):
            self.run_sample()
        self.assertEqual(self.native_calls, [(0, "segment"), (0, "track")])
        self.assertEqual(self.run_sample()["attempt_index"], 2)
        self.assertEqual(self.native_calls, [(0, "segment"), (0, "track"), (2, "segment"), (2, "track")])

    def test_judge_failure_does_not_invent_score_or_start_retry(self):
        with patch.object(runner, "judge_report", side_effect=RuntimeError("Synthetic judge failure")):
            with self.assertRaisesRegex(RuntimeError, "Synthetic judge failure"):
                self.run_sample()
        self.assertFalse((self.output_root / "corrective_retries").exists())
        self.assertTrue((self.output_root / "orchestrator/state_0001_report.json").exists())
        self.assertEqual(self.run_sample()["status"], "accepted")
        self.assertEqual(self.native_calls.count((0, "segment")), 1)

    def test_old_correct_low_confidence_uses_new_export_view_without_judge(self):
        self.answers = [0]
        self.confidence = 0.2
        entry = self.run_sample()
        path = Path(entry["report_path"])
        report = read(path)
        report.update(status="review_required", min_confidence=0.6)
        report.pop("acceptance_policy")
        write(path, report)
        before = path.read_bytes()
        changed = self.run_sample()
        self.assertEqual(changed["status"], "accepted")
        self.assertNotEqual(changed["report_path"], str(path))
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(len(builder.make_samples(changed, self.output_root)), 4)
        self.assertEqual(self.judge_calls, [])

    def test_mismatched_reuse_source_fails_before_new_orchestrator(self):
        self.scores = [0.9]
        self.cfg["distillation"]["max_full_retries"] = 0
        self.run_sample()
        path = self.output_root / "track/state_0001.json"
        stage = read(path)
        stage["run_signature"] = "different"
        write(path, stage)
        self.cfg["distillation"]["max_full_retries"] = 2
        with self.assertRaisesRegex(ValueError, "different samples or runs"):
            self.run_sample()
        self.assertFalse(any(attempt > 0 for attempt, _, _, _ in self.api_calls))

    def test_resume_interrupted_retry_does_not_reset_budget(self):
        self.fail_once = (1, "report_draft")
        with self.assertRaisesRegex(RuntimeError, "Synthetic interruption"):
            self.run_sample()
        self.assertEqual(self.native_module.SEGMENT_ROOT, "original-1")
        self.assertFalse((self.output_root / "corrective_retries/state_0001/attempt_2").exists())
        self.assertEqual(self.run_sample()["attempt_index"], 2)
        self.assertEqual(self.native_calls, [(i, stage) for i in range(3) for stage in ("segment", "track")])

    def test_old_wrong_review_report_can_retry_without_modifying_it(self):
        self.cfg["distillation"]["max_full_retries"] = 0
        entry = self.run_sample()
        path = Path(entry["report_path"])
        report = read(path)
        report.pop("attempt_index")
        report.pop("label_hint_all_stages")
        report["corrected"] = True
        write(path, report)
        before = path.read_bytes()
        self.cfg["distillation"]["max_full_retries"] = 2
        self.assertEqual(self.run_sample()["attempt_index"], 2)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.native_calls.count((0, "segment")), 1)

    def test_retry_limit_validation_and_single_retry(self):
        for value in (-1, 3, True, 1.5, "2", None):
            self.cfg["distillation"]["max_full_retries"] = value
            with self.assertRaisesRegex(ValueError, "max_full_retries"):
                self.run_sample()
        self.cfg["distillation"]["max_full_retries"] = 1
        self.assertEqual(self.run_sample()["attempt_index"], 1)
        self.assertFalse((self.output_root / "corrective_retries/state_0001/attempt_2").exists())

    def test_next_question_uses_original_roots_after_retry(self):
        self.run_sample()
        weights = self.native._sam3_segmenter
        self.row = {**self.row, "question_id": "state_0002"}
        self.answers = [0]
        entry = self.run_sample()
        self.assertEqual(entry["attempt_index"], 0)
        self.assertEqual(entry["report_path"], str(self.output_root / "orchestrator/state_0002_report.json"))
        self.assertEqual(self.native_module.SEGMENT_ROOT, "original-1")
        self.assertIs(self.native._sam3_segmenter, weights)

    def test_completed_attempts_remain_unchanged_during_later_retry(self):
        self.cfg["distillation"]["max_full_retries"] = 1
        first_entry = self.run_sample()
        before = {path: path.read_bytes() for path in self.output_root.rglob("*.json")
                  if path.name != "corrective_summary.json"}
        self.cfg["distillation"]["max_full_retries"] = 2
        final_entry = self.run_sample()
        self.assertNotEqual(first_entry["report_path"], final_entry["report_path"])
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_retry_budget_does_not_invalidate_old_config_but_sampling_does(self):
        old = copy.deepcopy(self.cfg)
        old["distillation"].pop("max_full_retries")
        record = task_resume.resolve_run(old, "mock", "")
        self.assertEqual(task_resume.resolve_run(self.cfg, "mock", "", record), record)
        legacy = {"signature": "old", "model": "mock", "api": "responses"}
        self.assertEqual(task_resume.resolve_run(self.cfg, "mock", "", legacy,
                                                saved_runtime=old, expected_runtime=self.cfg)["signature"], "old")
        changed = copy.deepcopy(self.cfg)
        changed["distillation"]["sample_interval"] = 10
        with self.assertRaises(ValueError):
            task_resume.resolve_run(changed, "mock", "", record)
        self.assertNotIn("max_full_retries", old["distillation"])
        self.assertEqual(self.cfg["distillation"]["max_full_retries"], 2)

    def test_main_records_skipped_best_wrong_result(self):
        import yaml
        self.answers = [1, 1, 1]
        self.scores = [0.8, 0.99, 0.1]
        self.cfg["distillation"]["sam3_python"] = sys.executable
        config_path = self.root / "test.yaml"
        atomic_text(config_path, yaml.safe_dump(self.cfg))
        with patch.object(runner, "configure", return_value="mock-teacher"), \
             patch.object(runner, "preflight"), patch.object(runner, "load_rows", return_value=[self.row]), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-test-key"}), \
             patch.object(sys, "argv", ["distill", "--questions", "mock", "--output", str(self.output_root), "-c", str(config_path)]):
            runner.main()
            skipped = [loads(line) for line in (self.output_root / "skipped_samples.jsonl").read_text().splitlines()]
            manifest = [loads(line) for line in (self.output_root / "build_input.jsonl").read_text().splitlines()]
            self.assertEqual(skipped, manifest)
            self.assertEqual(skipped[0]["attempt_index"], 1)
            self.assertEqual(skipped[0]["status"], "review_required")
            before = len(self.api_calls), len(self.judge_calls)
            runner.main()
            self.assertEqual((len(self.api_calls), len(self.judge_calls)), before)


def read_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())
