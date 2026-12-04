"""Offline validation for the portable video rubric, sampling and request cache."""
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from eval import video_llm_judge as judge
from task_data import dumps, file_hash, read


class VideoJudgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        frame = self.root/'frame.jpg'
        frame.write_bytes(b'image fixture')
        self.frames = [{'path': str(frame), 'source_frame': 0, 'seconds': 0,
                        'sha256': file_hash(frame)}]
        self.value = {**{k: 4 for k in judge.SCORES}, 'reason': 'Supported by the visible frames.'}
        self.calls = []
        self.finish = 'stop'
        self.response = dumps(self.value)
        def create(**kwargs):
            self.calls.append(kwargs)
            body = {'model': 'mock-snapshot', 'choices': [{'finish_reason': self.finish,
                    'message': {'content': self.response}}]}
            return SimpleNamespace(model_dump=lambda: body)
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def run_judge(self, **kwargs):
        values = dict(model='mock', endpoint='https://example.invalid/v1', cache_dir=self.root/'cache',
                      client=self.client)
        values.update(kwargs)
        return judge.judge_one('rubric', self.frames, **values)

    def test_exact_schema_rejects_booleans_extra_fields_and_outside_ratings(self):
        for change in ({'final_rate': True}, {'answer_score': 0}, {'final_rate': 5.1},
                       {'reason': ''}, {'extra': 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                judge.validate({**self.value, **change})

    def test_render_only_replaces_four_placeholders(self):
        row = {'question': 'What opens?', 'options': ['door', 'drawer'], 'answer_idx': [0, 1]}
        text = judge.render('{video}\n{instruction}\n{gold answer}\n{report}\n{"other": 1}',
                            row, 'The door opens. {video}', self.frames)
        self.assertIn('door\ndrawer', text)
        self.assertIn('The door opens. {video}', text)
        self.assertIn('{"other": 1}', text)

    def test_multimodal_request_cache_and_endpoint_invalidation(self):
        first = self.run_judge()
        self.assertEqual(first, self.run_judge())
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0]['messages'][0]['content'][1]['type'], 'image_url')
        self.run_judge(endpoint='https://different.invalid/v1')
        self.assertEqual(len(self.calls), 2)

    def test_truncated_response_saved_and_not_retried(self):
        self.finish = 'length'
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                self.run_judge()
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(list((self.root/'cache').glob('*.json')))

    def test_frame_tamper_rejected_before_api(self):
        Path(self.frames[0]['path']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Frame changed'):
            self.run_judge()
        self.assertFalse(self.calls)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg is required')
    def test_real_video_sampling_includes_last_frame(self):
        video = self.root/'video.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=blue:s=64x64:r=10:d=1',
                        '-c:v', 'libx264', '-threads', '1', str(video)], check=True, capture_output=True)
        frames = judge.sample_frames(video, self.root/'frames', hz=4)
        self.assertEqual([f['source_frame'] for f in frames], [0, 2, 5, 8, 9])
        self.assertTrue(all(file_hash(f['path']) == f['sha256'] for f in frames))


if __name__ == '__main__':
    unittest.main()
