"""Offline tests for adaptive scans, identity review, and invalid mask rejection."""
import copy
import json
import os
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from annotate import vlm_mask_grounded as grounding
from TubeletGraph.vlm import prompt_vlm
from distill_handyvqa import collect_tracking, grounding_scan_settings
from task_data import write
from task_prompts import tracking_prompts
from task_resume import resolve_run
from task_runtime import parse_worker_response
from task_tracking_guard import decode_mask, identify_with_review, identity_instructions, segment_identity
from utils import bmask_to_rle
from PIL import Image
import yaml


def identification(status='consistent', name='hand'):
    return ('OBJECT: ' + name + '\nSTATE: open\nMATERIAL: skin\nBBOX: center\n'
            'IDENTITY_STATUS: ' + status + '\nIDENTITY_REASON: The marked region supports this result.')


class ScanTests(unittest.TestCase):
    def test_empty_crop_retries_full_image_without_fabricating_masks(self):
        empty = np.zeros((10, 10), dtype=np.uint8)
        full = np.ones((10, 10), dtype=np.uint8)
        for recovered in (False, True):
            output = full if recovered else empty
            result_meta = {'total_objects': int(recovered),
                           'objects': [{'id': 1, 'prompt': 'book'}] if recovered else []}
            segment = Mock(side_effect=[(empty, {'total_objects': 0, 'objects': []}), (output, result_meta)])
            processor = types.SimpleNamespace(num_frames=2, get_frame_path=lambda i: str(i))
            _, mask, meta = grounding.scan_frames_for_objects(
                processor, ['book'], types.SimpleNamespace(segment=segment),
                types.SimpleNamespace(locate_group_bbox=lambda *a, **k: (1, 1, 5, 5)),
                num_frames_to_scan=1, prefer_prompt_coverage=True)
            self.assertEqual(segment.call_count, 2)
            self.assertIsNone(segment.call_args.kwargs['crop_bbox'])
            self.assertEqual(bool(mask.any()), recovered)
            self.assertTrue(meta['scan_audit'][0]['full_image_fallback'])
            self.assertEqual(meta['crop_fallback']['original_crop_bbox'], (1, 1, 5, 5))

    def scan(self, count=150, initial=5, extra=5, mode='missing'):
        seen = []
        def segment(path, *args, **kwargs):
            idx = int(path)
            seen.append(idx)
            mask = np.zeros((10, 10), dtype=np.uint8)
            prompts = [] if mode == 'empty' else ['hand']
            if mode == 'complete' or (mode == 'recover' and len(seen) > initial):
                prompts = ['hand', 'needle']
            for n, _ in enumerate(prompts, 1):
                mask[n:n+1] = n
            return mask, {'total_objects': len(prompts),
                          'objects': [{'id': i+1, 'prompt': p} for i, p in enumerate(prompts)]}
        processor = types.SimpleNamespace(num_frames=count, get_frame_path=lambda i: str(i))
        result = grounding.scan_frames_for_objects(processor, ['hand', 'needle'],
            types.SimpleNamespace(segment=segment), types.SimpleNamespace(locate_group_bbox=lambda *a, **k: None),
            num_frames_to_scan=initial, additional_frames_on_missing=extra, prefer_prompt_coverage=True)
        return seen, result

    def test_missing_targets_add_five_unique_frames(self):
        seen, (_, _, meta) = self.scan()
        self.assertEqual(seen[:5], [0, 30, 60, 90, 120])
        self.assertEqual(len(seen), 10)
        self.assertEqual(len(set(seen)), 10)
        self.assertEqual(meta['scan_frame_indices'], seen)
        self.assertEqual(meta['unresolved_entities'], ['needle'])

    def test_complete_initial_scan_uses_no_extra_frames(self):
        seen, _ = self.scan(mode='complete')
        self.assertEqual(len(seen), 5)

    def test_extra_anchor_has_complete_coverage_without_merging_frames(self):
        seen, (anchor, mask, meta) = self.scan(mode='recover')
        self.assertIn(anchor, seen[5:])
        self.assertEqual(set(np.unique(mask)), {0, 1, 2})
        self.assertEqual(meta['unresolved_entities'], [])

    def test_empty_scans_preserve_audit(self):
        seen, (_, mask, meta) = self.scan(mode='empty')
        self.assertEqual(len(seen), 10)
        self.assertFalse(mask.any())
        self.assertEqual(meta['unresolved_entities'], ['hand', 'needle'])

    def test_short_video_has_no_repeated_frames(self):
        seen, _ = self.scan(count=3)
        self.assertEqual(seen, [0, 1, 2])

    def test_single_image(self):
        seen, (_, _, meta) = self.scan(count=1)
        self.assertEqual(seen, [0])
        self.assertEqual(meta['scan_frame_indices'], [0])

    def test_budget_validation(self):
        for initial, extra in [(0, 5), (5, -1), (True, 5), (5, 1.5)]:
            with self.assertRaises(ValueError):
                grounding_scan_settings({'distillation': {'segment_scan_policy': 'missing_targets_v1',
                    'segment_initial_scan_frames': initial, 'segment_additional_scan_frames': extra}})


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((8, 8, 3), dtype=np.uint8)
        self.full = bmask_to_rle(np.ones((8, 8), dtype=bool))
        self.empty = bmask_to_rle(np.zeros((8, 8), dtype=bool))

    def test_masks_decode_before_use(self):
        value, reason = decode_mask(self.full, self.image.shape)
        self.assertTrue(value.all())
        self.assertIsNone(reason)
        self.assertEqual(decode_mask(self.empty, self.image.shape)[1], 'empty_mask')
        self.assertEqual(decode_mask(None, self.image.shape)[1], 'missing_mask')
        self.assertEqual(decode_mask({'counts': 'x', 'size': [8, 8]}, self.image.shape)[1], 'invalid_mask_encoding')
        self.assertEqual(decode_mask(self.full, (7, 8, 3))[1], 'mask_shape_mismatch')

    def test_render_never_returns_image_for_invalid_mask(self):
        for mask in [self.empty, None, {'bad': True}, np.ones((9, 9))]:
            with self.assertRaises(ValueError):
                prompt_vlm.get_masked_image(self.image, mask, np.array([255, 0, 0]))

    def test_state_pairs_skip_empty_endpoints_without_bridging(self):
        data = {'prediction': {str(i): {'0': self.empty if i == 2 else self.full} for i in range(7)}}
        with patch.object(prompt_vlm.imageio, 'imread', return_value=self.image), \
             patch.object(prompt_vlm, 'call_vlm', return_value='STATE_CHANGED: yes\nCHANGE_TYPE: movement\nCHANGE_DESCRIPTION: The hand moves.') as call:
            result = prompt_vlm.detect_state_changes(None, 'mock', ['unused']*7, data, '0',
                np.array([255, 0, 0]), 'pink', tracking_prompts('pink', 'cyan'), sample_interval=2)
        self.assertEqual(call.call_count, 1)
        self.assertEqual([(x['start_frame'], x['end_frame']) for x in result], [(4, 6)])
        self.assertTrue(all(x['reason'] == 'empty_mask' for x in data['tracking_audit']))

    def test_all_empty_state_pairs_make_no_requests_or_events(self):
        data = {'prediction': {'0': {'0': self.empty}, '1': {'0': self.empty}}}
        with patch.object(prompt_vlm.imageio, 'imread', return_value=self.image), patch.object(prompt_vlm, 'call_vlm') as call:
            self.assertEqual(prompt_vlm.detect_state_changes(None, 'mock', ['x', 'y'], data, '0',
                np.array([255, 0, 0]), 'pink', tracking_prompts('pink', 'cyan')), [])
        call.assert_not_called()

    def test_invalid_interaction_masks_make_no_requests(self):
        for pair in [(self.empty, self.full), (self.full, self.empty), (None, self.full)]:
            audit = []
            with patch.object(prompt_vlm, 'call_vlm') as call:
                result = prompt_vlm.analyze_object_interaction(None, 'mock', self.image, *pair,
                    np.array([255, 0, 0]), np.array([0, 255, 0]), 'pink', 'cyan',
                    tracking_prompts('pink', 'cyan'), audit=audit, frame_idx=5)
            self.assertIsNone(result)
            call.assert_not_called()
            self.assertTrue(audit)
            self.assertEqual(audit[0]['frame_idx'], 5)


class IdentityTests(unittest.TestCase):
    reference = {'instance_id': 'video_2', 'segment_mask_id': 2, 'segment_entity': 'right hand'}

    def test_equivalent_names_do_not_require_string_equality(self):
        call = Mock(return_value=identification(name='human hand'))
        info = identify_with_review(call, 'OBJECT:', object(), self.reference, 'pink')
        self.assertEqual(info['evidence_status'], 'usable')
        self.assertEqual(info['desc'], 'human hand')
        self.assertEqual(call.call_count, 1)

    def test_conflict_rechecks_once_and_preserves_both_results(self):
        call = Mock(side_effect=[identification('conflict', 'paper towel'), identification('consistent', 'hand')])
        info = identify_with_review(call, 'OBJECT:', object(), self.reference, 'pink')
        self.assertEqual(len(info['identity_checks']), 2)
        self.assertEqual(info['evidence_status'], 'usable')
        self.assertIn('final identity check', call.call_args_list[1].args[0])

    def test_unresolved_conflict_cannot_become_a_verified_identity(self):
        call = Mock(return_value=identification('conflict', 'paper towel'))
        info = identify_with_review(call, 'OBJECT:', object(), self.reference, 'pink')
        self.assertEqual(call.call_count, 2)
        self.assertEqual(info['desc'], 'unknown')
        self.assertEqual(info['evidence_status'], 'insufficient_identity')

    def test_uncertain_status_also_has_bounded_review(self):
        call = Mock(return_value=identification('uncertain', 'unknown'))
        self.assertEqual(identify_with_review(call, 'OBJECT:', object(), self.reference, 'pink')['evidence_status'],
                         'insufficient_identity')
        self.assertEqual(call.call_count, 2)

    def test_identity_fields_and_enum_are_validated_at_api_boundary(self):
        prompt = 'OBJECT: [name]\n' + identity_instructions(self.reference, 'pink')
        result = {k: v.strip() for k, v in (s.split(':', 1) for s in identification().splitlines())}
        blocks = [{'type': 'text', 'text': prompt}]
        raw = '<think>Check the contour.</think><answer>' + json.dumps(result) + '</answer>'
        self.assertIn('IDENTITY_STATUS: consistent', parse_worker_response(raw, '', blocks, 'tracking'))
        for replacement in ['yes', '']:
            invalid = dict(result, IDENTITY_STATUS=replacement)
            with self.assertRaises(ValueError):
                parse_worker_response('<think>Check.</think><answer>'+json.dumps(invalid)+'</answer>', '', blocks, 'tracking')

    def test_metadata_mapping_uses_mask_id_not_list_position(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'metadata.json'
            write(path, {'tracking_targets': [{'mask_id': 3, 'entity': 'table'}, {'mask_id': 2, 'entity': 'hand'}]})
            self.assertEqual(segment_identity('video_2', path)['segment_entity'], 'hand')
            with self.assertRaises(ValueError):
                segment_identity('video_9', path)

    def test_new_policies_invalidate_old_configuration_without_code_hashes(self):
        old = {'distillation': {'api': 'responses'}}
        saved = resolve_run(old, 'mock', '')
        for key, value in [('segment_scan_policy', 'missing_targets_v1'),
                           ('track_instance_policy', 'grounded_identity_v2'),
                           ('track_mask_policy', 'nonempty_masks_v1')]:
            new = copy.deepcopy(old)
            new['distillation'][key] = value
            with self.assertRaises(ValueError):
                resolve_run(new, 'mock', '', saved)

    def test_quality_gaps_reach_aggregation_with_source_indices(self):
        with tempfile.TemporaryDirectory() as name:
            write(Path(name)/'sample_1.json', {'obj_info': {'0': {'desc': 'unknown', 'evidence_status': 'insufficient_identity'}},
                'state_change_events': [], 'tracking_guard_version': 'nonempty_masks_v1',
                'tracking_audit': [{'operation': 'identify', 'frame_idx': 1, 'object_idx': '0', 'reason': 'empty_mask'}]})
            out = collect_tracking(name, {'source_frame_indices': [0, 5], 'timestamps_seconds': [0, 1/6]})
            self.assertEqual(out['state_changes'], [])
            self.assertEqual(out['tracking_quality'][0]['skipped_observations'][0]['source_frame'], 5)


class WorkerIntegrationTests(unittest.TestCase):
    """Run the real semantic worker entry point with a mocked API boundary."""
    def run_worker(self, empty_initial=False, identity_status='consistent', empty_added=False):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            images = root/'images/video'
            images.mkdir(parents=True)
            for i in range(3):
                Image.fromarray(np.full((8, 8, 3), 100, dtype=np.uint8)).save(images/f'{i:07d}.png')
            full = bmask_to_rle(np.ones((8, 8), dtype=bool))
            empty = bmask_to_rle(np.zeros((8, 8), dtype=bool))
            predictions = {str(i): {'0': empty if empty_initial else full} for i in range(3)}
            supix = copy.deepcopy(predictions)
            if empty_added:
                for value in supix.values():
                    value['1'] = empty
            write(root/'pred/custom-video-Ours/video_1.json', {'prediction': predictions, 'supix_masks': supix})
            write(root/'metadata.json', {'tracking_targets': [{'mask_id': 1, 'entity': 'hand'}]})
            cfg = {'paths': {'outdir': str(root/'pred')},
                   'datasets': {'custom': {'image_dir': str(root/'images'), 'image_format': '*.png', 'fps': 30}},
                   'vlm': {'init_color_rgb': [245, 0, 150], 'query_color_rgb': [0, 245, 245],
                           'init_color_name': 'pink', 'query_color_name': 'cyan'},
                   'distillation': {'track_instance_policy': 'grounded_identity_v2'}}
            (root/'cfg.yaml').write_text(yaml.safe_dump(cfg))
            requests = []
            def ask(prompt, **kwargs):
                texts = [x['text'] for x in kwargs['content'] if x['type'] == 'text']
                requests.append('\n'.join(texts))
                self.assertIn('IDENTITY_STATUS:', requests[-1])
                return identification(identity_status)
            environment = {'OVAD_TASK_CONTEXT': 'mock-only', 'OVAD_TASK_STAGE': 'track',
                           'OVAD_VLM_BACKBONE': 'openai', 'OVAD_VLM_MODEL': 'mock',
                           'OVAD_SEGMENT_METADATA': str(root/'metadata.json')}
            argv = ['prompt_vlm.py', '-c', str(root/'cfg.yaml'), '-p', 'custom-video-Ours', '--skip_state_change']
            with patch.dict(os.environ, environment), patch.object(sys, 'argv', argv), \
                 patch('openai.OpenAI'), patch('task_runtime.ask', side_effect=ask):
                runpy.run_path(str(Path(prompt_vlm.__file__)), run_name='__main__')
            saved = json.loads((root/'pred/custom-video-Ours_mock/video_1.json').read_text())
            return saved, requests

    def test_empty_initial_mask_never_reaches_api(self):
        saved, requests = self.run_worker(empty_initial=True)
        self.assertEqual(requests, [])
        self.assertEqual(saved['obj_info']['0']['evidence_status'], 'insufficient_mask')
        self.assertEqual(saved['state_change_events'], [])

    def test_identity_conflict_stops_semantics_after_two_checks(self):
        saved, requests = self.run_worker(identity_status='conflict')
        self.assertEqual(len(requests), 2)
        self.assertEqual(saved['obj_info']['0']['evidence_status'], 'insufficient_identity')
        self.assertEqual(saved['state_change_events'], [])

    def test_empty_added_track_skips_visibility_action_and_interaction_calls(self):
        saved, requests = self.run_worker(empty_added=True)
        self.assertEqual(len(requests), 1)  # Only initial identification.
        self.assertNotIn('1', saved['obj_info'])
        self.assertNotIn('interaction', saved['obj_info']['0'])
        operations = {x['operation'] for x in saved['tracking_audit']}
        self.assertTrue({'new_track', 'action', 'interaction'} <= operations)


if __name__ == '__main__':
    unittest.main()
