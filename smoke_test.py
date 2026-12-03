"""CPU smoke tests with synthetic data; no checkpoint downloads."""

import ast
import contextlib
import io
import json
import math
import re
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import numpy as np
from PIL import Image
import torch
import build_orchestrator_rl_data
import build_orchestrator_enhance_data
import build_tool_enhance_data
import eval_general
import inference
from orchestrator_prompts import SYSTEM_PROMPT, INSTRUCTION_PROMPT
from tool_space import TOOL_NAMES
from checkpoint_compat import normalize_tool_calls, normalize_teacher_report
from tool_space.track import _extract_tagged_json
import prep_physad_frames
import orchestrator_rl
import orchestrator_enhance
import tool_enhance
from data_utils import read_jsonl, write_jsonl, video_key

ROOT = Path(__file__).resolve().parent


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".smoke-", dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_split_integrity(self):
        seen = set()
        for split, expected in [("train", 5000), ("test", 1276), ("mask", 150)]:
            paths = (ROOT / "splits" / f"physad_{split}.txt").read_text().splitlines()
            self.assertEqual(len(paths), expected)
            self.assertEqual(len(set(paths)), expected)
            self.assertFalse(seen.intersection(paths))
            self.assertTrue(
                all(
                    not Path(p).is_absolute() and ".." not in Path(p).parts
                    for p in paths
                )
            )
            seen.update(paths)

    def test_supplied_corpus_and_path_rebasing(self):
        from prepare_physad import rebase_sft, relative_path

        train = set((ROOT / "splits" / "physad_train.txt").read_text().splitlines())
        videos, rounds, count = set(), [0, 0, 0, 0], 0
        with (ROOT / "data" / "PhysAD_VQA_sft.jsonl").open() as source:
            for line in source:
                row = json.loads(line)
                relative = relative_path(row["input"]).as_posix()
                self.assertIn(relative, train)
                videos.add(relative)
                self.assertEqual(row["system"], SYSTEM_PROMPT)
                self.assertEqual(row["instruction"], INSTRUCTION_PROMPT)
                self.assertTrue(row["output"])
                for text in [row["output"], *[turn[0] for turn in row["history"]]]:
                    match = re.search(r"<tool>\s*(.*?)\s*</tool>", text, re.DOTALL)
                    if match:
                        self.assertIn(json.loads(match.group(1))["name"], TOOL_NAMES)
                rounds[len(row["history"])] += 1
                count += 1
        self.assertEqual(count, 19812)
        self.assertEqual(len(videos), 4953)
        self.assertEqual(rounds, [4953] * 4)
        raw = read_jsonl(ROOT / "data" / "PhysAD_VQA.jsonl")
        self.assertEqual(len(raw), 6426)
        path = self.root / "rebase.jsonl"
        write_jsonl(
            path, [dict(input="data/Phys-AD/gear/train/0001.mp4", output="unchanged")]
        )
        rebase_sft(path, self.root / "Phys-AD", {"gear/train/0001.mp4"})
        result = read_jsonl(path)[0]
        self.assertEqual(
            result["input"], str(self.root / "Phys-AD" / "gear" / "train" / "0001.mp4")
        )
        self.assertEqual(result["output"], "unchanged")
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            rebase_sft(path, self.root / "Phys-AD", set())
        self.assertEqual(path.read_bytes(), before)

    def test_completion_loss_masks(self):
        class Processor:
            def __init__(self, side):
                self.tokenizer = SimpleNamespace(padding_side=side, pad_token_id=0)

            def apply_chat_template(
                self, messages, tokenize=False, add_generation_prompt=False
            ):
                text = ""
                for message in messages:
                    content = "".join(
                        b.get("text", "[image]") for b in message["content"]
                    )
                    text += "<" + message["role"] + ">" + content + "<end>"
                return text + ("<assistant>" if add_generation_prompt else "")

            def __call__(self, text, **kwargs):
                length = max(map(len, text))
                ids, masks = [], []
                for value in text:
                    row = [ord(c) + 1 for c in value]
                    pad = [0] * (length - len(row))
                    ids.append(
                        pad + row
                        if self.tokenizer.padding_side == "left"
                        else row + pad
                    )
                    masks.append([int(x != 0) for x in ids[-1]])
                return dict(
                    input_ids=torch.tensor(ids), attention_mask=torch.tensor(masks)
                )

        rows = [
            dict(
                input="synthetic",
                system="system context",
                instruction="input context",
                history=[],
                output="<state>short</state>",
            ),
            dict(
                input="synthetic",
                system="longer system context",
                instruction="longer input context",
                history=[],
                output="<state>a longer target</state>",
            ),
        ]
        for side in ["left", "right"]:
            processor = Processor(side)
            specialist = tool_enhance.TrackCollator(processor, 1, 8, 512, 4096)
            specialist._pil_frames = lambda item: [Image.new("RGB", (32, 32))]
            orchestrator = orchestrator_enhance.VQADataCollator(processor, 1, 512)
            orchestrator._load_pil_frames = lambda item: [Image.new("RGB", (32, 32))]
            with patch.object(
                orchestrator_enhance, "process_vision_info", return_value=([], None)
            ):
                for collator in [specialist, orchestrator]:
                    batch = collator(rows)
                    for index, row in enumerate(rows):
                        target = "".join(
                            chr(int(token) - 1)
                            for token in batch["labels"][index]
                            if token != -100
                        )
                        self.assertTrue(target.endswith(row["output"] + "<end>"))
                        self.assertNotIn("input context", target)
                        self.assertTrue(
                            torch.all(
                                batch["labels"][batch["attention_mask"] == 0] == -100
                            )
                        )
                        if collator is specialist:
                            self.assertEqual(target, row["output"] + "<end>")

    def test_tool_space_names_and_checkpoint_compatibility(self):
        self.assertEqual(TOOL_NAMES, ("segment", "narrate", "track"))
        self.assertEqual(orchestrator_rl.TOOL_ORDER, list(TOOL_NAMES))
        self.assertEqual(video_key("clip.mp4"), "clip")
        for name in TOOL_NAMES:
            self.assertTrue(callable(getattr(inference.ToolSpace, "tool_" + name)))
            call = "<tool>" + json.dumps(dict(name=name, arguments={})) + "</tool>"
            self.assertEqual(normalize_tool_calls(call), call)
            previous = {"segment": None, "narrate": "segment", "track": "narrate"}[name]
            self.assertEqual(orchestrator_rl._r_tool_sequence(call, previous), 1.0)
        for old, current in [("recog", "segment"), ("caption", "narrate")]:
            call = (
                "<think>inspect</think><tool>"
                + json.dumps(dict(name=old, arguments={}))
                + "</tool>"
            )
            normalized = normalize_tool_calls(call)
            self.assertIn('"name": "' + current + '"', normalized)
        self.assertEqual(normalize_tool_calls("<tool>[]</tool>"), "<tool>[]</tool>")
        malformed = '<tool>{"name": [], "arguments": {}}</tool>'
        self.assertEqual(normalize_tool_calls(malformed), malformed)
        self.assertEqual(
            normalize_teacher_report({"caption": "text"}), {"narration": "text"}
        )

    def test_source_and_training_arguments(self):
        for path in ROOT.rglob("*.py"):
            if path.name.startswith("_"):
                continue
            tree = ast.parse(path.read_text())
            compile(tree, str(path), "exec")
            if path.name == "orchestrator_rl.py":
                config = next(
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, ast.AnnAssign)
                    and isinstance(n.target, ast.Name)
                    and n.target.id == "grpo_kwargs"
                )
                supported = orchestrator_rl.GRPOConfig.__dataclass_fields__
                self.assertFalse(
                    {k.arg for k in config.value.keywords} - set(supported)
                )
        from transformers import TrainingArguments

        supported = TrainingArguments.__dataclass_fields__
        for name in ["orchestrator_enhance.py", "tool_enhance.py"]:
            tree = ast.parse((ROOT / name).read_text())
            for n in ast.walk(tree):
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)
                    and n.func.id == "TrainingArguments"
                ):
                    self.assertFalse({k.arg for k in n.keywords} - set(supported))

    def test_video_and_frame_loading(self):
        import cv2

        video = self.root / "clip.mp4"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48)
        )
        self.assertTrue(writer.isOpened())
        for i in range(12):
            writer.write(np.full((48, 64, 3), i * 15, dtype=np.uint8))
        writer.release()
        frames = self.root / "Phys-AD" / "gear" / "test" / "crack" / "0001"
        self.assertEqual(prep_physad_frames._extract(video, frames, 32, 90), 12)
        self.assertEqual(len(inference._load_frames_evenly(str(frames), 8, 24)), 8)
        loaded = tool_enhance.load_frames(str(video), 25, 8)
        self.assertEqual(len(loaded), 8)
        self.assertTrue(
            all(
                max(img.size) <= 24
                for img in inference._load_frames_evenly(str(frames), 8, 24)
            )
        )
        self.assertEqual(
            len(orchestrator_enhance.extract_frames_from_video(str(video), 3)), 4
        )
        self.assertEqual(
            video_key(
                str(video.parent / "PhysAD" / "gear" / "test" / "crack" / "0001.mp4")
            ),
            video_key(str(frames)),
        )

    def test_training_data_builders_and_rl_merge(self):
        video = self.root / "Phys-AD" / "gear" / "train" / "0001.mp4"
        objects = (
            self.root
            / "segment"
            / "PhysAD"
            / "gear"
            / "train"
            / "0001_mask"
            / "obj.json"
        )
        report = (
            self.root
            / "orchestrator"
            / "PhysAD"
            / "gear"
            / "train"
            / "0001_report.json"
        )
        objects.parent.mkdir(parents=True)
        report.parent.mkdir(parents=True)
        objects.write_text(json.dumps(["gear"]))
        change = dict(
            obj_id="1",
            obj_name="gear",
            start_frame=0,
            end_frame=2,
            description="gear rotates",
        )
        report.write_text(
            json.dumps(
                dict(
                    narration="A gear rotates.",
                    state_changes=[change],
                    identified_events=["rotation"],
                    reasoning_trace=[dict(step_name="observation", output="rotation")],
                    anomalies=[],
                    overall_confidence=0.8,
                    summary="Normal",
                )
            )
        )
        source = self.root / "vqa.jsonl"
        write_jsonl(source, [dict(video_path=str(video), split="train")])
        corpus = self.root / "orchestrator_enhance.jsonl"
        with patch.dict(
            os.environ,
            SEGMENT_ROOT=str(self.root / "segment"),
            ORCHESTRATOR_ROOT=str(self.root / "orchestrator"),
        ):
            build_orchestrator_enhance_data.create_multi_round_dataset(source, corpus)
        rows = read_jsonl(corpus)
        self.assertEqual([len(r["history"]) for r in rows], [0, 1, 2, 3])
        track = self.root / "track.jsonl"
        build_tool_enhance_data.build(corpus, track)
        specialist = read_jsonl(track)
        self.assertEqual(len(specialist), 1)
        self.assertEqual(
            _extract_tagged_json(specialist[0]["output"], "state")["state_changes"],
            [change],
        )
        self.assertEqual(
            rows[-1]["history"][2][1],
            "<information>"
            + inference._summarise_state_changes([change], ["rotation"])
            + "</information>",
        )
        cache = self.root / "environment" / "hintfree"
        cache.mkdir(parents=True)
        (cache / (video_key(str(video)) + ".json")).write_text(
            json.dumps(
                dict(
                    objects=["new gear"],
                    narrate="new narrate",
                    track="new states",
                    adapter="base",
                )
            )
        )
        output = self.root / "orchestrator_rl.jsonl"
        args = SimpleNamespace(
            cache_root=str(cache.parent),
            subset=str(source),
            split_tag="train",
            input=str(corpus),
            output=str(output),
            min_coverage=1.0,
        )
        self.assertEqual(build_orchestrator_rl_data.mode_merge(args), 0)
        history = read_jsonl(output)[-1]["history"]
        self.assertIn("new gear", history[0][1])
        self.assertIn("new narrate", history[1][1])
        self.assertIn("new states", history[2][1])

    def test_cache_model_isolation(self):
        path = self.root / "cache.json"
        first = inference.ToolCache(path, tool_model="model-a")
        first.put("narrate", {}, "narrate a", {})
        self.assertEqual(first.get("narrate", {})["result"], "narrate a")
        self.assertIsNone(
            inference.ToolCache(path, tool_model="model-b").get("narrate", {})
        )
        self.assertIsNone(inference.ToolCache(path, mode="off").get("narrate", {}))

    def run_agent(self, replies):
        frames = self.root / "Phys-AD" / "gear" / "test" / "crack" / "0001"
        frames.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24)).save(frames / "0000000.jpg")
        agent = inference.AgenticSystem(base_dir=str(ROOT), tool_cache_mode="off")
        messages = []
        responses = iter(replies)

        def generate(history):
            messages.append(json.loads(json.dumps(agent._serialize_messages(history))))
            return next(responses)

        agent._generate = generate
        entry = dict(
            video_path=str(frames),
            orig_video_path="/dataset/Phys-AD/gear/test/crack/0001.mp4",
        )
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(inference, "ORCHESTRATOR_ROOT", self.root / "reports")
            )
            stack.enter_context(
                patch.object(inference, "CHAT_LOG_ROOT", self.root / "chat")
            )
            stack.enter_context(
                patch.object(
                    inference,
                    "_REGISTRY",
                    SimpleNamespace(
                        orchestrator_model_id="synthetic", track_adapter_id="synthetic"
                    ),
                )
            )
            stack.enter_context(patch.object(tempfile, "tempdir", str(self.root)))
            stack.enter_context(
                patch.object(
                    inference.ToolSpace, "tool_segment", return_value='["gear"]'
                )
            )
            result = agent.infer_sample(str(frames), entry)
        report = json.loads(Path(result["report_path"]).read_text())
        return report, messages

    def test_agent_loop_and_failures(self):
        tool = '<think>inspect</think><tool>{"name":"segment","arguments":{}}</tool>'
        answer = '<think>done</think><answer>{"reasoning_trace":"rotation", "anomalies":[], "summary":"Normal", "overall_confidence":0.8}</answer>'
        report, messages = self.run_agent([tool, answer])
        self.assertTrue(report["converged"])
        self.assertEqual(report["turns_used"], 2)
        self.assertEqual(report["video_name"], "gear_test_crack_0001")
        self.assertEqual(
            messages[1][-1]["content"][0]["text"], '<information>["gear"]</information>'
        )
        for bad in [
            "<answer>{broken}</answer>",
            "<answer>[]</answer>",
            '<answer>{"anomalies":["bad"]}</answer>',
        ]:
            report, _ = self.run_agent([bad])
            self.assertFalse(report["converged"])
            self.assertTrue(eval_general._is_failure(report))
        report, messages = self.run_agent([tool] * 5)
        self.assertEqual(report["turns_used"], 5)
        self.assertFalse(report["converged"])
        self.assertIn(
            inference.FINAL_ROUND_NOTICE, messages[-1][-1]["content"][0]["text"]
        )
        report, _ = self.run_agent(["<tool>[]</tool>", answer])
        self.assertTrue(report["converged"])
        self.assertFalse(list(self.root.glob("stvad_*")))

    def test_rewards(self):
        with patch.object(
            orchestrator_rl, "_SIMILARITY", orchestrator_rl._AnomalySimilarity("dice")
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                orchestrator_rl._reward_selftest()
            for text in [
                "garbage",
                "<answer>[]</answer>",
                "<tool>[]</tool>",
                '<answer>{"anomalies":[null]}</answer>',
            ]:
                score = orchestrator_rl.reward_func(
                    [""],
                    [text],
                    turn_type=["answer"],
                    gt_output=[""],
                    last_tool=[""],
                    gt_context=["normal"],
                )[0]
                self.assertTrue(math.isfinite(score))
                self.assertGreaterEqual(score, 0)
                self.assertLessEqual(score, 1)
        self.assertEqual(eval_general.compute_auroc([0, 1], [0.1, 0.9]), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
