"""Test YAML sampling, source timing, native checkpoints, and output isolation."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import distill_handyvqa as runner
from task_data import atomic_text, file_hash, read, write
from task_resume import resolve_run, tracking_checkpoint
from task_sampling import (add_source_times, frame_seconds, prepare_tracking_frames,
                           sampling_settings, select_positions)


class SelectionTests(unittest.TestCase):
    def test_stride_one_is_identity(self):
        self.assertEqual(select_positions(150, 1, 120), list(range(150)))

    def test_stride_five_retains_anchor_and_last(self):
        positions = select_positions(150, 5, 120)
        self.assertEqual(positions, list(range(0, 150, 5)) + [149])
        self.assertEqual(positions.index(120), 24)
        self.assertEqual(len(select_positions(150, 5, 122)), 32)

    def test_short_sequence_and_large_stride(self):
        self.assertEqual(select_positions(1, 500, 0), [0])
        self.assertEqual(select_positions(3, 500, 1), [0, 1, 2])

    def test_invalid_settings_are_rejected(self):
        for field in ("tracking_frame_stride", "sample_interval"):
            for bad in (0, -1, True, 1.5, "5", None):
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    sampling_settings({field: bad})
        for anchor in (-1, 3, True):
            with self.assertRaises(ValueError):
                select_positions(3, 1, anchor)


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.frames = self.root / "work/frames/video"
        for i in range(12):
            atomic_text(self.frames / f"{i:07d}.jpg", f"image {i}")
        self.mask = self.root / "mask.png"
        atomic_text(self.mask, "mask fixture")
        self.first = {"frames_dir": str(self.frames), "source_frame_indices": list(range(12)),
                      "mask_frame_id": 7, "mask_path": str(self.mask), "recommended_fps": 4}
        self.settings = {"tracking_frame_stride": 5, "sample_interval": 2}

    def prepare(self):
        return prepare_tracking_frames(self.root, "video", self.first, self.settings, 29.97)

    def test_reindexing_images_anchor_and_exact_times(self):
        mapping, path = self.prepare()
        self.assertEqual(mapping["source_frame_indices"], [0, 5, 7, 10, 11])
        self.assertEqual(mapping["mask_frame_id"], 2)
        self.assertEqual(read(path), mapping)
        self.assertAlmostEqual(mapping["native_fps"], 29.97 / 5)
        self.assertAlmostEqual(frame_seconds(2, 29.97, mapping), 7 / 29.97)
        for name, source_index in zip(mapping["frame_names"], mapping["source_frame_indices"]):
            self.assertEqual((Path(mapping["frames_dir"]) / name).read_text(), f"image {source_index}")
        self.assertEqual(len(list(self.frames.iterdir())), 12)

    def test_resume_does_not_rewrite_images(self):
        mapping, _ = self.prepare()
        files = sorted(Path(mapping["frames_dir"]).iterdir())
        before = [(file_hash(p), p.stat().st_mtime_ns) for p in files]
        self.assertEqual(self.prepare()[0], mapping)
        self.assertEqual(before, [(file_hash(p), p.stat().st_mtime_ns) for p in files])

    def test_missing_sampled_image_is_restored(self):
        mapping, _ = self.prepare()
        file = Path(mapping["frames_dir"]) / mapping["frame_names"][0]
        file.unlink()
        self.prepare()
        self.assertEqual(file.read_text(), "image 0")

    def test_changed_settings_or_images_are_rejected(self):
        mapping, _ = self.prepare()
        self.settings["sample_interval"] = 3
        with self.assertRaisesRegex(ValueError, "frame mapping"):
            self.prepare()
        self.settings["sample_interval"] = 2
        atomic_text(Path(mapping["frames_dir"]) / "0000000.jpg", "wrong image")
        with self.assertRaisesRegex(ValueError, "differs"):
            self.prepare()

    def test_changed_source_or_mask_is_rejected(self):
        self.prepare()
        atomic_text(self.mask, "different mask")
        with self.assertRaisesRegex(ValueError, "frame mapping"):
            self.prepare()

    def test_stride_one_keeps_legacy_directory_and_fps(self):
        self.settings["tracking_frame_stride"] = 1
        mapping, _ = self.prepare()
        self.assertEqual(mapping["frames_dir"], str(self.frames))
        self.assertEqual(mapping["native_fps"], 4)
        self.assertEqual(mapping["mask_frame_id"], 7)

    def test_event_times_use_source_indices_not_nominal_fps(self):
        mapping, _ = self.prepare()
        value = {"start_frame": 1, "end_frame": 2, "analysis_frame_idx": 4, "object_start_frame_idx": 2}
        result = add_source_times(value, mapping)
        self.assertEqual(result["start_source_frame"], 5)
        self.assertEqual(result["end_source_frame"], 7)
        self.assertAlmostEqual(result["end_time_seconds"] - result["start_time_seconds"], 2 / 29.97)
        self.assertEqual(result["analysis_source_frame"], 11)
        self.assertNotIn("start_source_frame", value)
        with self.assertRaises(ValueError):
            frame_seconds(5, 29.97, mapping)

    def test_collector_enriches_old_cached_native_events(self):
        mapping, _ = self.prepare()
        event = {"start_frame": 1, "end_frame": 2, "description": "turn"}
        directory = self.root / "native"
        write(directory / "video_1.json", {"obj_info": {"0": {"desc": "card", "state_changes": [event]}},
                                          "state_change_events": [event]})
        result = runner.collect_tracking(directory, mapping)
        self.assertEqual(result["state_changes"][0]["end_source_frame"], 7)
        self.assertEqual(result["objects"][0]["obj_info"]["0"]["state_changes"][0]["end_source_frame"], 7)
        self.assertNotIn("end_source_frame", read(directory / "video_1.json")["state_change_events"][0])

    def test_sampled_native_checkpoint_uses_mapping(self):
        from PIL import Image
        mask = Image.new("P", (2, 2))
        mask.putpalette([c for i in range(256) for c in (i, i, i)])
        mask.putdata([0, 1, 1, 255])
        mask.save(self.mask)
        mapping, _ = self.prepare()
        work = self.root / "work"
        config = {"paths": {"outdir": str(work / "_pred_out")}, "task_sampling": mapping,
                  "datasets": {"custom": {"image_dir": str(Path(mapping["frames_dir"]).parent),
                                          "image_format": "*.jpg", "fps": mapping["native_fps"]}}}
        config_path = work / "configs/custom_video.yaml"
        write(config_path, config)
        frames = {str(i): {} for i in range(5)}
        write(work / "_pred_out/custom-video-Ours/video_1.json", {"prediction": frames, "supix_masks": frames})
        result = tracking_checkpoint(self.root, "video", self.first, "mock", sampling=mapping)
        self.assertEqual(result["mask_frame_id"], 2)
        config["task_sampling"] = {**mapping, "source_frame_indices": [0, 5, 8, 10, 11]}
        write(config_path, config)
        with self.assertRaisesRegex(ValueError, "different frame mapping"):
            tracking_checkpoint(self.root, "video", self.first, "mock", sampling=mapping)

    def test_native_dataset_accepts_fractional_fps_and_persists_mapping(self):
        from PIL import Image
        import quick_run
        from omegaconf import OmegaConf
        mask = Image.new("P", (2, 2))
        mask.putpalette([c for i in range(256) for c in (i, i, i)])
        mask.putdata([0, 1, 1, 255])
        mask.save(self.mask)
        mapping, mapping_path = self.prepare()
        work = self.root / "work"
        config = {"paths": {"outdir": str(work / "_pred_out")},
                  "datasets": {"custom": {"image_dir": str(work / "dataset/images"),
                                          "anno_dir": str(work / "dataset/masks"),
                                          "split_dir": str(work / "splits"), "fps": 30}}}
        config_path = self.root / "runtime.yaml"
        write(config_path, config)
        def worker(command, description):
            saved = OmegaConf.to_container(OmegaConf.load(command[command.index("-c") + 1]), resolve=True)
            self.assertEqual(saved["task_sampling"], mapping)
            self.assertEqual(saved["datasets"]["custom"]["fps"], 29.97 / 5)
            self.assertEqual(command[command.index("--mask_frame_id") + 1], "2")
            (work / "_pred_out/custom-video-Ours_mock").mkdir(parents=True)
            return True
        argv = ["quick_run.py", "-c", str(config_path), "--input_dir", mapping["frames_dir"],
                "--input_mask", str(self.mask), "--fps", str(mapping["native_fps"]), "--mask_frame_id", "2"]
        previous = Path.cwd()
        try:
            os.chdir(work)
            with patch.dict(os.environ, {"OVAD_TASK_CONTEXT": "fixture", "OVAD_VLM_MODEL": "mock",
                                        "OVAD_FRAME_MAP": str(mapping_path)}), patch("sys.argv", argv), \
                    patch.object(quick_run, "run_command", side_effect=worker):
                quick_run.main()
        finally:
            os.chdir(previous)
        self.assertTrue((work / "_pred_out/video").is_dir())


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"OVAD_VLM_MODEL": "mock", "OVAD_VLM_BASE_URL": "endpoint"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.cfg = {"distillation": {"tracking_frame_stride": 1, "sample_interval": 10, "api": "responses"},
                    "paths": {}, "datasets": {"custom": {}}, "vlm": {}}

    def save(self, cfg, directory):
        write(directory / "run.json", {**resolve_run(cfg, "mock", "endpoint"), "model": "mock", "api": "responses"})
        write(directory / "runtime.yaml", runner.runtime_configuration(cfg, directory))

    def test_new_and_unchanged_runs_keep_requested_directory(self):
        self.assertEqual(runner.select_output(self.cfg, self.root, "mock", "endpoint"), self.root)
        self.save(self.cfg, self.root)
        self.assertEqual(runner.select_output(self.cfg, self.root, "mock", "endpoint"), self.root)

    def test_sampling_changes_select_variant_and_resume_it(self):
        self.save(self.cfg, self.root)
        original = file_hash(self.root / "run.json")
        self.cfg["distillation"].update(tracking_frame_stride=5, sample_interval=3)
        expected = self.root / "sampling_runs/stride5_interval3"
        self.assertEqual(runner.select_output(self.cfg, self.root, "mock", "endpoint"), expected)
        self.save(self.cfg, expected)
        self.assertEqual(runner.select_output(self.cfg, self.root, "mock", "endpoint"), expected)
        self.assertEqual(file_hash(self.root / "run.json"), original)

    def test_other_changes_are_not_silently_allowed(self):
        self.save(self.cfg, self.root)
        self.cfg["distillation"]["sample_interval"] = 25
        self.cfg["distillation"]["api"] = "chat"
        with self.assertRaises(ValueError):
            runner.select_output(self.cfg, self.root, "mock", "endpoint")

    def test_legacy_record_without_source_code_checks(self):
        self.save(self.cfg, self.root)
        write(self.root / "run.json", {"signature": "opaque-legacy", "model": "mock", "api": "responses"})
        self.assertEqual(runner.select_output(self.cfg, self.root, "mock", "endpoint"), self.root)
        self.cfg["distillation"]["tracking_frame_stride"] = 5
        self.assertEqual(runner.select_output(self.cfg, self.root, "mock", "endpoint"),
                         self.root / "sampling_runs/stride5_interval10")


if __name__ == "__main__":
    unittest.main()
