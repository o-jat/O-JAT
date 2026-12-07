"""Exercise actual upstream call sites with a fake API client, without loading models."""
import importlib.util
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from task_data import atomic_text, dumps, read, write
from task_prompts import SYSTEM_PROMPT


@unittest.skipUnless(importlib.util.find_spec("cv2") and importlib.util.find_spec("torch"), "Use a configured worker Python")
class NativeHookTests(unittest.TestCase):
    def test_native_grounding_narrate_and_tracking_use_common_boundary(self):
        import pipeline
        from annotate.vlm_mask_grounded import VLMObjectDetector
        from TubeletGraph.vlm import prompt_vlm
        with tempfile.TemporaryDirectory() as name, patch.dict(os.environ):
            root = Path(name)
            context = root / "context.json"
            write(context, {"row": {"question_id": "fixture", "question": "What is visible?", "options": ["card", "cup"], "answer_idx": [0]},
                            "sample_dir": str(root), "api": "responses", "max_output_tokens": 1024})
            os.environ.update(OVAD_TASK_CONTEXT=str(context), OVAD_VLM_MODEL="mock-teacher", OVAD_TASK_STAGE="segment",
                              OPENAI_API_KEY="synthetic-test-key")
            image = root / "frame.jpg"
            atomic_text(image, "synthetic image bytes")
            requests, values = [], [["card"], {"narrate": "A card is visible.", "fps": 3}, "yes"]
            def create(**kwargs):
                requests.append(kwargs)
                return types.SimpleNamespace(output_text="<think>Visible evidence.</think><answer>" + dumps(values.pop(0)) + "</answer>")
            fake = types.SimpleNamespace(responses=types.SimpleNamespace(create=create))
            detector = VLMObjectDetector(model="mock-teacher")
            detector._cached_client = fake
            self.assertEqual(detector.detect_objects(str(image)), ["card"])
            client = object.__new__(pipeline._OpenAIResponsesClient)
            client.client, client.model = fake, "mock-teacher"
            system, prompt = pipeline._narrate_prompts(1, "card", "generic")
            self.assertEqual(system, SYSTEM_PROMPT)
            self.assertNotIn("anomal", prompt.lower())
            self.assertEqual(client.query(prompt, [str(image)]), "<NARRATE>A card is visible.</NARRATE><FPS>3</FPS>")
            os.environ["OVAD_TASK_STAGE"] = "track"
            self.assertEqual(prompt_vlm.get_system_prompt(), SYSTEM_PROMPT)
            task = prompt_vlm.get_enhanced_message_prompts("pink", "blue")["frame_check"]
            self.assertEqual(prompt_vlm.call_vlm(fake, "mock-teacher", "ignored legacy system", task), "yes")
            self.assertTrue(all(item["input"][0]["content"] == SYSTEM_PROMPT for item in requests))
            saved = list((root / "vlm_responses").rglob("*.json"))
            self.assertEqual(len(saved), 3)
            self.assertEqual({read(p)["system"] for p in saved}, {SYSTEM_PROMPT})


if __name__ == "__main__":
    unittest.main()
