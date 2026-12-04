import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

path = Path(__file__).parent/'rl_checkpoint.py'
if not path.exists():
    path = Path(__file__).parent/'training-code/gu_sft/rl_checkpoint.py'
spec = importlib.util.spec_from_file_location('tested_checkpoint', path)
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)


def write_checkpoint(root, step, publish=True):
    folder = root/f'checkpoint-{step}'
    folder.mkdir()
    (folder/'trainer_state.json').write_text(json.dumps({'global_step':step}))
    for name in ['rng_state.pth','optimizer.pt','scheduler.pt','model.safetensors']:
        (folder/name).write_bytes(b'CPU-test save ordering fixture')
    if publish:
        cp.mark_checkpoint_complete(folder, 1, False)
    return folder


class CheckpointPruneTests(unittest.TestCase):
    def run_save(self, fail):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = write_checkpoint(root, 10)
            latest = write_checkpoint(root, 20)
            class Base:
                def _save_checkpoint(self, model, trial):
                    if old.exists():
                        raise AssertionError('Checkpoint10 must be deleted before writing30')
                    if not cp.is_complete_checkpoint(latest):
                        raise AssertionError('Checkpoint20 must remain complete')
                    if fail:
                        raise OSError('injected write failure')
                    write_checkpoint(root, 30, publish=False)
                def _rotate_checkpoints(self, *args, **kwargs):
                    pass
            class Trainer(cp.CompleteCheckpointMixin, Base):
                def _get_output_dir(self, trial):return str(root)
                def is_world_process_zero(self):return True
            trainer = Trainer()
            trainer.state = SimpleNamespace(global_step=30)
            trainer.args = SimpleNamespace(save_total_limit=2, world_size=1, should_save=True)
            trainer.accelerator = SimpleNamespace(wait_for_everyone=lambda:None)
            trainer.is_deepspeed_enabled = False
            if fail:
                with self.assertRaisesRegex(OSError, 'injected write failure'):
                    trainer._save_checkpoint(None, None)
            else:
                trainer._save_checkpoint(None, None)
                self.assertTrue(cp.is_complete_checkpoint(root/'checkpoint-30'))
            self.assertFalse(old.exists())
            self.assertTrue(cp.is_complete_checkpoint(latest))

    def test_oldest_deleted_before_next_checkpoint_is_written(self):
        self.run_save(False)

    def test_last_good_checkpoint_survives_failed_new_save(self):
        self.run_save(True)

    def test_only_complete_checkpoint_is_never_pruned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);latest=write_checkpoint(root,5)
            self.assertEqual(cp.prune_before_save(root,10,2),[])
            self.assertTrue(cp.is_complete_checkpoint(latest))

    def test_partial_newer_checkpoint_cannot_displace_last_good_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);latest=write_checkpoint(root,10)
            partial=write_checkpoint(root,20,publish=False)
            self.assertEqual(cp.prune_before_save(root,30,2),[])
            self.assertTrue(cp.is_complete_checkpoint(latest))
            self.assertTrue(partial.exists())


if __name__ == '__main__':unittest.main()
