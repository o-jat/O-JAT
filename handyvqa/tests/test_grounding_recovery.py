"""Dense rechecking must not turn missing visual evidence into a target."""
import unittest
from unittest.mock import patch
import distill_handyvqa as runner


class GroundingRecoveryTests(unittest.TestCase):
    def check(self, results, attempt=0):
        with patch('pipeline._select_caption_frames', side_effect=lambda path, max_frames: list(range(max_frames))) as frames, \
                patch.object(runner, 'stage_answer', side_effect=results) as answer:
            result = runner.select_grounding({'question_id': 'test'}, 'frames', ['book'], 'A book.', attempt=attempt)
        return result, frames, answer

    def test_visible_target_needs_no_extra_request(self):
        value = {'question_relevant_entities': ['book']}
        result, frames, answer = self.check([value])
        self.assertEqual(result, value)
        self.assertEqual(answer.call_count, 1)
        self.assertEqual(frames.call_args.kwargs['max_frames'], 8)

    def test_empty_targets_recheck_more_frames_and_keep_empty_if_unsupported(self):
        value = {'question_relevant_entities': []}
        result, frames, answer = self.check([value, value])
        self.assertEqual(result, value)
        self.assertEqual([c.kwargs['max_frames'] for c in frames.call_args_list], [8, 32])
        self.assertEqual(answer.call_args.kwargs['name'], 'grounding_recheck')

    def test_recheck_can_recover_a_visually_supported_target(self):
        result, frames, _ = self.check([{'question_relevant_entities': []}, {'question_relevant_entities': ['book']}], attempt=1)
        self.assertEqual(result['question_relevant_entities'], ['book'])
        self.assertEqual([c.kwargs['max_frames'] for c in frames.call_args_list], [24, 32])
