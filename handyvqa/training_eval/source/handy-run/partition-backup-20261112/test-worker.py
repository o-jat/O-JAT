import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

D = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('worker', D/'worker.py')
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    source = root/'source'
    test = root/'data'
    test.mkdir()
    row = dict(question_id='q1', input='clip.mp4', instruction='question')
    (test/'test_prompts.jsonl').write_text(json.dumps(row)+'\n')
    cfg = dict(test_dir=str(test), source_output=str(source), model='/models/expected')
    assert w.pending_ids(cfg, ['q1']) == ['q1']
    shard = source/'shard-0'
    (shard/'records').mkdir(parents=True)
    record = dict(row, context='tool_rollout', stop_reason='final_answer')
    (shard/'records/q1.json').write_text(json.dumps(record))
    (shard/'run.json').write_text(json.dumps(dict(model=dict(path='/models/wrong'), question_ids=['q1'])))
    assert w.pending_ids(cfg, ['q1']) == ['q1'], 'Do not reuse a different model'
    (shard/'run.json').write_text(json.dumps(dict(model=dict(path=cfg['model']), question_ids=['q1'])))
    before = {p: p.read_bytes() for p in source.rglob('*.json')}
    assert w.pending_ids(cfg, ['q1']) == []
    assert all(p.read_bytes() == data for p, data in before.items()), 'Source is read-only'
    (root/'config').mkdir()
    cfg.update(batches=[['q1']], tools_config='tools.json', max_turns=8, max_new_tokens=2048, question_timeout_seconds=1800)
    (root/'config/test.json').write_text(json.dumps(cfg))
    with patch.object(w, 'D', root), patch.object(w.subprocess, 'run') as run:
        w.policy('test', 0, ['4','5','6','7'])
        run.assert_not_called()
    record['stop_reason'] = 'invalid'
    (shard/'records/q1.json').write_text(json.dumps(record))
    with patch.object(w, 'D', root), patch.object(w.subprocess, 'run') as run:
        w.policy('test', 0, ['4','5','6','7'])
        command = run.call_args.args[0]
        assert command[command.index('--tool-gpu')+1] == '6,7'
        assert run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'] == '4,5,6,7'
        assert command[command.index('--output-dir')+1].startswith(str(root/'results'))
        assert '--resume' not in command
        out = root/'results/test/batch-000'
        out.mkdir(parents=True)
        (out/'run.json').write_text('{}')
        w.policy('test', 0, ['4','5','6','7'])
        assert '--resume' in run.call_args.args[0]
print('PASS: source identity, read-only checks, skip completed work, disjoint GPUs, separate output, resume')
