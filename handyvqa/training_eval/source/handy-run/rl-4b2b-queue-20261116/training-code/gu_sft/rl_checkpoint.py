"""Publish resumable checkpoints only after every rank has finished saving."""
import json
import logging
import os
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)
COMPLETE_MARKER = "checkpoint_complete.json"


def _validate_contents(folder, record):
    step = int(folder.name.removeprefix("checkpoint-"))
    if record["version"] != 1 or record["step"] != step:
        raise ValueError("Checkpoint marker version or step mismatch")
    state = json.loads((folder / "trainer_state.json").read_text())
    if state["global_step"] != step:
        raise ValueError("Trainer step does not match checkpoint directory")
    files = record["files"]
    if not files or "trainer_state.json" not in files:
        raise ValueError("Missing checkpoint file inventory")
    for name, size in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or size <= 0:
            raise ValueError("Invalid checkpoint inventory entry")
        if (folder / relative).stat().st_size != size:
            raise ValueError(f"Missing or truncated checkpoint file: {name}")
    world = record["world_size"]
    if type(world) is not int or world < 1:
        raise ValueError("Invalid checkpoint world size")
    required = ({"rng_state.pth"} if world == 1 else
                {f"rng_state_{rank}.pth" for rank in range(world)})
    if record["deepspeed"]:
        required.add("latest")
        tag = (folder / "latest").read_text().strip()
        if not tag or Path(tag).name != tag:
            raise ValueError("Invalid DeepSpeed checkpoint tag")
        # Legacy markers were written only for ZeRO-3. ZeRO-2 stores one
        # replicated model state plus an optimizer partition from every rank.
        stage = record.get("zero_stage", 3)
        if stage not in (2, 3):
            raise ValueError("Unsupported DeepSpeed checkpoint stage")
        if stage == 2:
            required.add(f"{tag}/mp_rank_00_model_states.pt")
        for rank in range(world):
            if stage == 3:
                required.add(f"{tag}/zero_pp_rank_{rank}_mp_rank_00_model_states.pt")
            required.add(f"{tag}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")
    else:
        required.update(("optimizer.pt", "scheduler.pt"))
        weights = {"model.safetensors", "pytorch_model.bin", "adapter_model.safetensors",
                   "adapter_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json"}
        if not weights.intersection(files):
            raise ValueError("Missing model weights")
        for index in weights.intersection(files):
            if index.endswith(".index.json"):
                required.update(json.loads((folder / index).read_text())["weight_map"].values())
    if not required.issubset(files):
        raise ValueError(f"Missing resume state: {sorted(required - files.keys())}")


def mark_checkpoint_complete(folder, world_size, deepspeed, zero_stage=3):
    folder = Path(folder)
    record = dict(version=1, step=int(folder.name.split("-")[-1]),
                  job_id=os.environ.get('SLURM_JOB_ID'),
                  array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'),
                  array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'),
                  world_size=world_size, deepspeed=deepspeed,
                  zero_stage=zero_stage if deepspeed else 0,
                  files={str(p.relative_to(folder)): p.stat().st_size
                         for p in folder.rglob("*") if p.is_file()
                         and p.name not in (COMPLETE_MARKER, COMPLETE_MARKER + ".tmp")})
    _validate_contents(folder, record)
    temporary = folder / (COMPLETE_MARKER + ".tmp")
    with temporary.open("w") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, folder / COMPLETE_MARKER)


def is_complete_checkpoint(folder):
    try:
        folder = Path(folder)
        record = json.loads((folder / COMPLETE_MARKER).read_text())
        _validate_contents(folder, record)
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def latest_complete_checkpoint(output_dir):
    candidates = [p for p in Path(output_dir).glob("checkpoint-*")
                  if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()]
    for folder in sorted(candidates, key=lambda p: int(p.name.split("-")[-1]), reverse=True):
        if is_complete_checkpoint(folder):
            return str(folder)
        logger.warning("Skipping incomplete checkpoint: %s", folder)
    return None


def prune_before_save(output_dir, next_step, save_total_limit):
    """Make room for the new save while retaining the newest valid predecessor."""
    if not save_total_limit or save_total_limit < 1:
        return []
    candidates = [p for p in Path(output_dir).glob('checkpoint-*')
                  if p.is_dir() and not p.is_symlink()
                  and p.name.removeprefix('checkpoint-').isdigit()
                  and int(p.name.removeprefix('checkpoint-')) != next_step
                  and is_complete_checkpoint(p)]
    candidates.sort(key=lambda p: int(p.name.removeprefix('checkpoint-')))
    keep = max(1, int(save_total_limit)-1)
    removed = []
    for folder in candidates[:-keep]:
        logger.info('Removing older checkpoint before the next save: %s', folder)
        shutil.rmtree(folder)
        removed.append(str(folder))
    return removed


class CompleteCheckpointMixin:
    """Retain the newest predecessor, then publish the next complete save."""

    def _save_checkpoint(self, model, trial):
        run_dir = self._get_output_dir(trial=trial)
        folder = Path(run_dir) / f"checkpoint-{self.state.global_step}"
        if self.is_world_process_zero():
            prune_before_save(run_dir, self.state.global_step, self.args.save_total_limit)
            # A retried save at the same step must not retain an old marker.
            (folder / COMPLETE_MARKER).unlink(missing_ok=True)
        self.accelerator.wait_for_everyone()
        self._checkpoint_write_in_progress = True
        try:
            super()._save_checkpoint(model, trial)
            self.accelerator.wait_for_everyone()
            if self.is_world_process_zero():
                stage = self.model_wrapped.zero_optimization_stage() if self.is_deepspeed_enabled else 0
                mark_checkpoint_complete(folder, self.args.world_size, self.is_deepspeed_enabled,
                                         zero_stage=stage)
            self.accelerator.wait_for_everyone()
        finally:
            self._checkpoint_write_in_progress = False
        if self.args.should_save:
            self._rotate_checkpoints(output_dir=run_dir)
        self.accelerator.wait_for_everyone()

    def _rotate_checkpoints(self, *args, **kwargs):
        if not getattr(self, "_checkpoint_write_in_progress", False):
            return super()._rotate_checkpoints(*args, **kwargs)

    def _sorted_checkpoints(self, output_dir=None, checkpoint_prefix="checkpoint", use_mtime=False):
        # Partial directories neither count toward retention nor displace a
        # completed checkpoint. Numeric step order is reliable on scratch.
        return [p for p in super()._sorted_checkpoints(
            output_dir=output_dir, checkpoint_prefix=checkpoint_prefix, use_mtime=False)
                if is_complete_checkpoint(p)]
