"""Field-labelled tracking responses and persistent, request-local format retries."""
import copy
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from task_data import dumps, file_hash, read, write
from task_prompts import tracking_prompts
import task_runtime as runtime


FIELDS = {"OBJECT": "soap pump", "STATE": "upright", "MATERIAL": "plastic",
          "BBOX": "beside the sink", "IDENTITY_STATUS": "consistent",
          "IDENTITY_REASON": "The contour marks the pump."}
TASK = tracking_prompts("pink", "cyan")["identify"][0][1] + "\nIDENTITY_STATUS: [status]\nIDENTITY_REASON: [reason]"
BLOCKS = [{"type": "text", "text": TASK},
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,fixture", "detail": "low"}}]


def response(value):
    return "<think>The pump is visible.</think><answer>" + dumps(value) + "</answer>"


def parse(value):
    return runtime.parse_worker_response(value, "Identify.", BLOCKS, "tracking")


class FieldTests(unittest.TestCase):
    def test_extra_summary_is_not_in_downstream_answer(self):
        value = {**FIELDS, "EVIDENCE_SUMMARY": "Extra evidence description."}
        expected = "\n".join(f"{k}: {v}" for k, v in FIELDS.items())
        self.assertEqual(parse(response(value)), expected)
        self.assertEqual(parse(response(dict(reversed(list(value.items()))))), expected)

    def test_extra_field_can_hold_an_object_without_leaking_to_downstream(self):
        self.assertEqual(parse(response({**FIELDS, "EXTRA": {"summary": "ignored"}})), parse(response(FIELDS)))

    def test_labelled_text_can_have_multiline_fields_and_extra_fields(self):
        text = ('EVIDENCE_SUMMARY: visible dispenser\nextra explanation\n'
                'IDENTITY_REASON: The contour\nmarks the pump.\n'
                'MATERIAL: plastic\nBBOX: beside the sink\nOBJECT: soap pump\n'
                'IDENTITY_STATUS: consistent\nSTATE:\nupright')
        self.assertEqual(parse(response(text)), parse(response(FIELDS)))
        self.assertEqual(parse('<think>Visible pump.</think><answer>' + text + '</answer>'), parse(response(FIELDS)))

    def test_think_fields_cannot_fill_missing_answer_fields(self):
        raw = '<think>MATERIAL: plastic</think><answer>' + dumps({k: v for k, v in FIELDS.items() if k != 'MATERIAL'}) + '</answer>'
        with self.assertRaisesRegex(ValueError, 'MATERIAL'):
            parse(raw)

    def test_think_fields_never_override_answer(self):
        raw = '<think>OBJECT: cup\nSTATE: broken</think><answer>' + dumps(FIELDS) + '</answer>'
        self.assertEqual(parse(raw), parse(response(FIELDS)))

    def test_required_values_remain_strict(self):
        for field, value in [('STATE', ''), ('BBOX', None), ('MATERIAL', []), ('IDENTITY_STATUS', 'maybe')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                parse(response({**FIELDS, field: value}))

    def test_duplicate_labels_and_json_keys_remain_errors(self):
        text = '\n'.join(f'{k}: {v}' for k, v in FIELDS.items())
        for raw in (response(text + '\nOBJECT: cup'), response(text + '\nEXTRA: one\nEXTRA: two'),
                    '<think>Visible pump.</think><answer>' + dumps(FIELDS)[:-1] + ',"OBJECT":"cup"}</answer>'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse(raw)

    def test_invalid_wrappers_are_not_repaired_from_think(self):
        valid = response(FIELDS)
        for raw in (dumps(FIELDS), valid + valid, valid + 'outside',
                    valid.replace('upright', '<think>upright</think>'), None, ''):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse(raw)

    def test_action_extra_fields_are_filtered(self):
        blocks = [{'type': 'text', 'text': tracking_prompts('pink', 'cyan')['action'][0][1]}]
        expected = {'action': 'press', 'object_change': 'pump moves', 'material_released': 'unknown'}
        result = runtime.parse_worker_response(response({**expected, 'EVIDENCE_SUMMARY': 'visible pump'}), '', blocks, 'tracking')
        self.assertEqual(result, dumps(expected))


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'samples' / 'fixture'
        self.context = self.root / 'context.json'
        write(self.context, {'row': {'question_id': 'fixture', 'question': 'How does the pump move?',
                                   'options': ['press', 'turn'], 'answer_idx': [0]},
                             'sample_dir': str(self.root), 'api': 'responses', 'max_output_tokens': 1000})
        env = patch.dict(os.environ, OVAD_TASK_CONTEXT=str(self.context), OVAD_VLM_MODEL='mock', OVAD_TASK_STAGE='stage2')
        env.start()
        self.addCleanup(env.stop)
        self.requests = []
        self.responses = []
        def create(**kwargs):
            self.requests.append(copy.deepcopy(kwargs))
            value = self.responses.pop(0)
            if isinstance(value, Exception):
                raise value
            return types.SimpleNamespace(output_text=value,
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=value))])
        self.client = types.SimpleNamespace(responses=types.SimpleNamespace(create=create),
                                            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))

    def ask(self):
        return runtime.ask('Identify.', content=BLOCKS, client=self.client, name='tracking')

    def canonical(self):
        return next(p for p in (self.root / 'vlm_responses/stage2').glob('tracking_*.json') if not p.name.endswith('.error.json'))

    def archive(self):
        return self.root / 'vlm_format_retries/stage2' / self.canonical().stem

    def test_success_after_retry_preserves_raw_records_and_reuses_selected_cache(self):
        bad = response({k: v for k, v in FIELDS.items() if k != 'MATERIAL'})
        good = response({**FIELDS, 'EVIDENCE_SUMMARY': 'Extra evidence.'})
        self.responses = [bad, good]
        self.assertEqual(self.ask(), parse(good))
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(read(self.archive() / 'attempt_0.json')['response'], bad)
        self.assertEqual(read(self.archive() / 'attempt_1.json')['response'], good)
        selected = read(self.canonical())
        self.assertEqual(selected['response'], good)
        self.assertEqual(selected['format_retry_index'], 1)
        self.assertEqual(selected['parent_signature'], read(self.archive() / 'attempt_0.json')['signature'])
        self.assertNotEqual(selected['signature'], selected['parent_signature'])
        before = file_hash(self.canonical())
        self.assertEqual(self.ask(), parse(good))
        self.assertEqual(file_hash(self.canonical()), before)
        self.assertEqual(len(self.requests), 2)
        runtime.assert_no_errors(self.root)
        from distill_handyvqa import collect_responses
        self.assertEqual(collect_responses(Path(self.temp.name)), [selected])
        first, retry = self.requests[0]['input'], self.requests[1]['input']
        self.assertEqual(first[0], retry[0])
        self.assertEqual(first[1]['content'], retry[1]['content'][:-1])
        self.assertIn('Include each key exactly once.', retry[1]['content'][-1]['text'])

    def test_maximum_two_retries_survives_resume(self):
        self.responses = [response({})] * 3
        for _ in range(2):
            with self.assertRaises(ValueError):
                self.ask()
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(len(list(self.archive().glob('attempt_[0-9].json'))), 3)
        error = read(self.canonical().with_suffix('.error.json'))
        self.assertTrue(error['format_retries_exhausted'])
        self.assertEqual(error['max_format_retries'], 2)
        with self.assertRaises(ValueError):
            runtime.assert_no_errors(self.root)

    def test_invalid_legacy_cache_can_retry_without_repeating_initial_request(self):
        self.responses = [response(FIELDS)]
        self.ask()
        path = self.canonical()
        cached = read(path)
        cached['response'] = response({})
        write(path, cached)
        self.responses = [response(FIELDS)]
        self.ask()
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(read(self.archive() / 'attempt_0.json')['response'], response({}))

    def test_legacy_extra_fields_need_no_api_or_rewrite(self):
        raw = response({**FIELDS, 'EVIDENCE_SUMMARY': 'Extra evidence.'})
        self.responses = [raw]
        self.ask()
        path = self.canonical()
        before = file_hash(path)
        write(path.with_suffix('.error.json'), {'error_type': 'ValueError', 'error_message': 'Old exact-field check failed'})
        self.ask()
        self.assertEqual(file_hash(path), before)
        self.assertEqual(len(self.requests), 1)
        self.assertTrue((self.archive() / 'resolved_error.json').exists())

    def test_interrupted_retry_consumes_its_slot(self):
        self.responses = [response({}), RuntimeError('transport failure'), response(FIELDS)]
        with self.assertRaises(RuntimeError):
            self.ask()
        self.assertTrue((self.archive() / 'attempt_1.request.json').exists())
        self.assertFalse((self.archive() / 'attempt_1.json').exists())
        self.assertEqual(read(self.archive() / 'attempt_1.error.json')['error_type'], 'RuntimeError')
        self.assertEqual(self.ask(), parse(response(FIELDS)))
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(read(self.canonical())['format_retry_index'], 2)
        self.assertEqual(read(self.archive() / 'attempt_1.error.json')['error_type'], 'RuntimeError')

    def test_chat_api_keeps_same_images_and_original_instructions(self):
        context = read(self.context)
        context['api'] = 'chat'
        write(self.context, context)
        self.responses = [response({}), response(FIELDS)]
        self.ask()
        first, retry = self.requests[0]['messages'], self.requests[1]['messages']
        self.assertEqual(first[0], retry[0])
        self.assertEqual(first[1]['content'], retry[1]['content'][:-1])
        self.assertEqual(self.requests[1]['temperature'], 0)

    def test_empty_api_response_is_archived_and_retried(self):
        self.responses = [None, response(FIELDS)]
        self.assertEqual(self.ask(), parse(response(FIELDS)))
        self.assertIsNone(read(self.archive() / 'attempt_0.json')['response'])

    def test_saved_successful_retry_recovers_after_interruption_before_promotion(self):
        self.responses = [response({}), response(FIELDS)]
        self.ask()
        write(self.canonical(), read(self.archive() / 'attempt_0.json'))
        self.assertEqual(self.ask(), parse(response(FIELDS)))
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(read(self.canonical())['format_retry_index'], 1)

    def test_nontracking_calls_keep_existing_retry_policy(self):
        self.responses = ['invalid format']
        with self.assertRaises(ValueError):
            runtime.ask('Caption.', client=self.client, name='caption')
        self.assertEqual(len(self.requests), 1)

    def test_grounding_bbox_retries_tool_call_and_word_coordinate(self):
        prompt = 'Use NORMALIZED coordinates: {"x1": <int>, "y1": <int>, "x2": <int>, "y2": <int>}'
        good = {'x1': 0, 'y1': 20, 'x2': 95, 'y2': 100}
        self.responses = ['<think>Visible card.</think><tool>{"name":"recog"}</tool>',
                          '<think>Visible card.</think><answer>{"x1":0,"y1":20,"x2": ninety-five,"y2":100}</answer>',
                          response(good)]
        self.assertEqual(runtime.ask(prompt, client=self.client, name='grounding'), dumps(good))
        self.assertEqual(len(self.requests), 3)
        runtime.ask(prompt, client=self.client, name='grounding')
        self.assertEqual(len(self.requests), 3)
        runtime.assert_no_errors(self.root)

    def test_bbox_schema_rejects_strings_booleans_bounds_and_order(self):
        prompt = 'NORMALIZED coordinates "x1" "y1" "x2" "y2"'
        good = dict(x1=0, y1=0, x2=95, y2=100)
        for value in [{**good, 'x2': '95'}, {**good, 'x1': False}, {**good, 'x2': 101},
                      {**good, 'x2': 0}, {**good, 'extra': 1}, []]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                runtime.parse_worker_response(response(value), prompt, [], 'grounding')
        self.assertEqual(runtime.parse_worker_response(response(None), prompt, [], 'grounding'), 'null')


if __name__ == '__main__':
    unittest.main()
