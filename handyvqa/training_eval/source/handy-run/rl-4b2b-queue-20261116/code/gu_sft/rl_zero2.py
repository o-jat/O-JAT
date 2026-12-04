"""Narrow backport of DeepSpeed PR #7967 for the pinned RL environment."""
import functools
import hashlib
import inspect
import logging


def install_zero2_offload_accumulation_fix(config):
    """Retain every microbatch gradient, without modifying shared site-packages.

    DeepSpeed 0.18.2 copies the accumulated gradient to CPU only on microstep
    zero. Subsequent microsteps add that stale buffer, then discard their sum.
    The upstream fix copies the sum back on every microstep. Apply only to the
    audited implementation; a changed dependency requires a fresh audit.
    https://github.com/deepspeedai/DeepSpeed/pull/7967
    """
    zero = (config or {}).get("zero_optimization", {})
    if zero.get("stage") != 2 or zero.get("offload_optimizer", {}).get("device") != "cpu":
        return False
    import deepspeed
    from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer

    original = DeepSpeedZeroOptimizer.async_accumulate_grad_in_cpu_via_gpu
    if getattr(original, "_gu_offload_accumulation_fix", False):
        return True
    fingerprint = hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
    if (deepspeed.__version__ != "0.18.2" or fingerprint !=
            "c2f1ebd2ad5833cc2a3d2a54f6d4cedb06e3384e0d60201aef298bc07132b560"):
        raise RuntimeError("ZeRO-2 CPU-offload implementation changed; audit accumulation before training")

    @functools.wraps(original)
    def accumulate_and_persist(self, param):
        original(self, param)
        if self.micro_step_id > 0:
            param_id = self.get_param_id(param)
            accumulated = self.get_param_gradient_attribute(param).data.view(-1)
            if self.fp16_master_weights_and_gradients:
                _, source_offset, _, num_elements = self.grad_position[param_id]
                accumulated = accumulated.narrow(0, source_offset, num_elements)
            self.accumulated_grads_in_cpu[param_id].data.copy_(accumulated, non_blocking=True)

    accumulate_and_persist._gu_offload_accumulation_fix = True
    DeepSpeedZeroOptimizer.async_accumulate_grad_in_cpu_via_gpu = accumulate_and_persist
    logging.getLogger(__name__).warning("Applied DeepSpeed #7967: retain all ZeRO-2 CPU-offloaded microbatch gradients")
    return True
