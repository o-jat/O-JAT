"""Exercise split isolation, real FFmpeg clipping, and verified resume without APIs."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import clip_ego4d as clipping
from task_data import atomic_text, dumps, file_hash, read


class SelectionFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.questions = self.root / "input.jsonl"
        self.row = {"question_id": "state_0001", "question_type": "state", "video_id": "source-1",
                    "time": 0.2, "question": "Which side is visible?", "options": ["front", "back"],
                    "answer_idx": [0], "optional_split": "train"}

    def save(self, *rows):
        atomic_text(self.questions, "".join(dumps(r) + "\n" for r in rows))


class SelectionTests(SelectionFixture):
    def test_selects_only_training_and_supported_categories(self):
        self.save(self.row, {**self.row, "question_id": "state_val", "optional_split": "val"},
                  {**self.row, "question_id": "action_0001", "question_type": "action"})
        self.assertEqual(clipping.select_questions(self.questions), [{**self.row, "split": "train"}])
        self.assertEqual(clipping.select_questions(self.questions, split="val")[0]["split"], "val")

    def test_conflicting_splits_are_not_relabeled_as_training(self):
        self.save({**self.row, "split": "train", "optional_split": "val"})
        with self.assertRaisesRegex(ValueError, "conflicting split"):
            clipping.select_questions(self.questions)

    def test_rejects_unsafe_ids_duplicates_and_invalid_times(self):
        for update in ({"question_id": "../escape"}, {"video_id": "../source"},
                       {"time": -1}, {"time": True}, {"answer_idx": [True]}):
            with self.subTest(update=update):
                self.save({**self.row, **update})
                with self.assertRaises(ValueError):
                    clipping.select_questions(self.questions)
        self.save(self.row, self.row)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            clipping.select_questions(self.questions, limit=1)

    def test_dry_run_checks_sources_and_leaves_no_output(self):
        self.save(self.row)
        output = self.root / "output"
        with self.assertRaises(FileNotFoundError):
            clipping.prepare(self.questions, self.root, output, dry_run=True)
        (self.root / "source-1.mp4").write_bytes(b"not decoded during a dry run")
        result = clipping.prepare(self.questions, self.root, output, dry_run=True)
        self.assertEqual(result["questions"], 1)
        self.assertFalse(output.exists())


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class ClippingTests(SelectionFixture):
    def setUp(self):
        super().setUp()
        self.source = self.root / "source-1.mp4"
        # Deliberately use a non-30-FPS source to exercise explicit output normalization.
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        "color=c=blue:s=96x64:r=24:d=2", "-c:v", "libx264", "-threads", "1",
                        "-pix_fmt", "yuv420p", str(self.source)], check=True, capture_output=True)
        self.save(self.row, {**self.row, "question_id": "state_0002", "time": 1.8})
        self.output = self.root / "clips"

    def run_clip(self, **kwargs):
        return clipping.prepare(self.questions, self.root, self.output, height=64,
                                half_window=0.5, preset="ultrafast", threads=1, **kwargs)

    def test_boundary_clips_feed_distillation_and_resume_without_source_changes(self):
        from distill_handyvqa import load_rows
        original_hash = file_hash(self.source)
        first = self.run_clip()
        self.assertEqual((first["created"], first["sources"]), (2, 1))
        rows = load_rows(self.output / "questions.jsonl", self.output / "videos", None)
        self.assertEqual([r["question_id"] for r in rows], ["state_0001", "state_0002"])
        for qid, start, end in (("state_0001", 0, 0.7), ("state_0002", 1.3, 2)):
            record = read(self.output / "records" / f"{qid}.json")
            self.assertAlmostEqual(record["start_seconds"], start)
            self.assertAlmostEqual(record["end_seconds"], end)
            self.assertAlmostEqual(record["fps"], 30)
        second = self.run_clip()
        self.assertEqual((second["created"], second["reused"]), (0, 2))
        self.assertEqual(file_hash(self.source), original_hash)

    def test_resume_rejects_tampered_clip_and_keeps_manifest(self):
        self.run_clip()
        manifest = (self.output / "questions.jsonl").read_bytes()
        clip = self.output / "videos/state/state_0001.mp4"
        clip.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "clip changed"):
            self.run_clip()
        self.assertEqual((self.output / "questions.jsonl").read_bytes(), manifest)
        self.assertEqual(clip.read_bytes(), b"changed")

    def test_changed_settings_require_new_output(self):
        self.run_clip()
        with self.assertRaisesRegex(ValueError, "settings changed"):
            clipping.prepare(self.questions, self.root, self.output, height=128)

    def test_out_of_source_timestamp_does_not_publish_manifest(self):
        self.save({**self.row, "time": 2.1})
        with self.assertRaisesRegex(ValueError, "outside the source"):
            self.run_clip()
        self.assertFalse((self.output / "questions.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
