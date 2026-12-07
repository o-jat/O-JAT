"""Compatibility fixes for the pinned TRL 0.24.0 / Qwen3-VL stack."""
from copy import deepcopy
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path

import torch
from trl import GRPOTrainer
from trl.trainer.utils import RepeatSampler

from .rl_checkpoint import CompleteCheckpointMixin
from .rl_logging import CompletionJournal, summarize_completions


def freeze_visual_parameters(model):
    """Freeze Qwen's entire visual module, including its merger, before Adam."""
    names, frozen = [], 0
    for name, parameter in model.named_parameters():
        if 'visual' in name.split('.'):
            parameter.requires_grad_(False)
            names.append(name)
            frozen += getattr(parameter, 'ds_numel', parameter.numel())
    if not names:
        raise ValueError('Requested vision freeze but no visual parameters were found')
    trainable = sum(getattr(p, 'ds_numel', p.numel()) for p in model.parameters() if p.requires_grad)
    if not trainable:
        raise ValueError('Vision freeze left no trainable language parameters')
    return dict(vision_frozen=True, frozen_vision_parameters=frozen,
                trainable_parameters=trainable, frozen_vision_tensors=len(names),
                frozen_parameter_names=names)


def align_generation_sampling(model, generation_config):
    """Keep Transformers' model-default fallback consistent with GRPO sampling.

    Transformers 4.57 replaces globally-default values (including temperature=1
    and top_p=1) with checkpoint generation defaults even when GRPO explicitly
    supplied them. Align only sampling fields on the in-memory policy; leave
    token IDs and the checkpoint on disk untouched.
    """
    model.generation_config = deepcopy(model.generation_config)
    fields = ("do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty")
    for name in fields:
        setattr(model.generation_config, name, getattr(generation_config, name))
    return {name: getattr(model.generation_config, name) for name in fields}


class EpochRepeatSampler(RepeatSampler):
    """TRL's repeat layout with a permutation determined only by seed/epoch."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator().manual_seed((self.seed or 0) + self.epoch)
        indices = (torch.randperm(self.num_samples, generator=generator).tolist()
                   if self.shuffle else list(range(self.num_samples)))
        for start in range(0, self.num_samples - self.batch_size + 1, self.batch_size):
            chunk = indices[start:start + self.batch_size]
            for _ in range(self.repeat_count):
                for index in chunk:
                    yield from [index] * self.mini_repeat_count


class HandVQAGRPOTrainer(CompleteCheckpointMixin, GRPOTrainer):
    """Preserve TRL's GRPO objective while making sampler/save resume reliable."""

    def __init__(self, *args, freeze_vision_encoder=False, completion_log_dir=None,
                 reward_parameters=None, tool_sft_coef=0.0, answer_judge=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.completion_journal = None
        self._generation_index = 0
        self.tool_sft_coef = tool_sft_coef
        self._tool_sft_token_cache = {}
        self.answer_judge = answer_judge
        if freeze_vision_encoder:
            report = freeze_visual_parameters(self.model)
            destination = Path(self.args.output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            (destination/f'vision-freeze-rank{self.accelerator.process_index}.json').write_text(
                json.dumps(report, indent=2)+'\n')
            logging.getLogger(__name__).info('Frozen vision parameters: %d; trainable language parameters: %d',
                                            report['frozen_vision_parameters'], report['trainable_parameters'])
        # Record actual policy trainability before optimizer creation. The
        # reference model and dedicated judge remain frozen independently.
        vision = [(n,p) for n,p in self.model.named_parameters() if 'visual' in n.split('.')]
        count = lambda p: getattr(p,'ds_numel',p.numel())
        trainability = dict(vision_frozen=bool(freeze_vision_encoder),
            vision_parameters=sum(count(p) for _,p in vision),
            trainable_vision_parameters=sum(count(p) for _,p in vision if p.requires_grad),
            trainable_parameters=sum(count(p) for p in self.model.parameters() if p.requires_grad))
        destination = Path(self.args.output_dir)
        destination.mkdir(parents=True,exist_ok=True)
        (destination/f'policy-trainability-rank{self.accelerator.process_index}.json').write_text(
            json.dumps(trainability,indent=2)+'\n')
        if completion_log_dir:
            session = os.environ.get('GU_RL_LOG_SESSION', os.environ.get('SLURM_JOB_ID', 'local'))
            session += ':'+os.environ.get('GU_RL_PHASE', 'train')
            self.completion_journal = CompletionJournal(completion_log_dir,
                self.accelerator.process_index, self.accelerator.num_processes, session,
                self.num_generations, reward_parameters or {})
        if not self.use_vllm:
            sampling = align_generation_sampling(self.model, self.generation_config)
            logging.getLogger(__name__).info("Pinned policy generation sampling: %s", sampling)

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        if self.completion_journal is not None:
            self._generation_records = self.completion_journal.generated(
                inputs, prompts, completions, completion_ids_list, self.state.global_step,
                self._step, self._generation_index)
            self._generation_index += 1
        rewards = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        self._generation_skip_mask = None
        if getattr(self,'answer_judge',None) is not None:
            receipts = self.answer_judge.last_results
            if len(receipts) != len(inputs):
                raise ValueError('Judge receipt/completion counts differ')
            flags=torch.tensor([isinstance(r,dict) and r.get('status')=='unscorable' for r in receipts],
                               device=rewards.device,dtype=torch.bool)
            flags=self.accelerator.gather(flags)
            # A group may span training ranks. Exclude all of its completions
            # rather than compare scored reports against an unavailable score.
            self._generation_skip_mask=flags.view(-1,self.num_generations).any(dim=1).repeat_interleave(
                self.num_generations)
            if self.completion_journal is not None:
                for record,receipt in zip(self._generation_records,receipts):
                    record['judge_result'] = receipt
        if self.completion_journal is not None:
            weights = self.reward_weights.to(device=rewards.device)
            self._generation_rewards = (rewards*weights.unsqueeze(0)).nansum(dim=1).detach()
        return rewards

    def _generate_and_score_completions(self, inputs):
        result = super()._generate_and_score_completions(inputs)
        skip=getattr(self,'_generation_skip_mask',None)
        if skip is not None:
            start=self.accelerator.process_index*len(inputs)
            local_skip=skip[start:start+len(inputs)]
            result['advantages']=result['advantages'].masked_fill(local_skip,0.)
            # Mask KL as well as policy-gradient loss. Other groups and the
            # fixed batch/accumulation schedule are preserved.
            result['completion_mask']=result['completion_mask'].masked_fill(local_skip.unsqueeze(1),0)
            mode='train' if self.model.training else 'eval'
            self._metrics[mode]['judge/skipped_completion_fraction'].append(skip.float().mean().item())
            previous=list(self._logs['advantages'])
            n=len(skip)
            previous[-n:]=[0. if flag else value for flag,value in zip(skip.tolist(),previous[-n:])]
            self._logs['advantages'].clear()
            self._logs['advantages'].extend(previous)
            if self.completion_journal is not None:
                for record,flag in zip(self._generation_records,local_skip.tolist()):
                    record['optimization_skipped']=flag
        if getattr(self, 'tool_sft_coef', 0) > 0:
            self._attach_tool_sft_targets(result, inputs)
        if self.completion_journal is not None:
            from accelerate.utils import gather_object
            start = self.accelerator.process_index*len(inputs)
            local = self.completion_journal.scored(self._generation_records,
                self._generation_rewards[start:start+len(inputs)].cpu().tolist(),
                result['advantages'].detach().cpu().tolist())
            summaries = summarize_completions(gather_object(local), self.num_generations)
            mode = 'train' if self.model.training else 'eval'
            for stage, metrics in summaries.items():
                for key, value in metrics.items():
                    if key not in ('completion_count', 'group_count'):
                        self._metrics[mode][f'quality/{stage}/{key}'].append(value)
            if self.accelerator.is_main_process:
                self.completion_journal.append('generation-metrics.jsonl', [dict(
                    policy_step=self.state.global_step, session=self.completion_journal.session,
                    generation=self._generation_index-1, metrics=summaries)])
        return result

    def _attach_tool_sft_targets(self, result, inputs):
        """Carry fixed gold targets through TRL's joint shuffle and batch split."""
        from .data import parse_action
        targets = []
        tokenizer = getattr(self.processing_class, 'tokenizer', self.processing_class)
        for row in inputs:
            if row['turn_type'] != 'tool':
                targets.append([])
                continue
            text = row['gt_output']
            kind, payload = parse_action(text)
            if kind != 'tool' or payload['name'] != row['expected_tool']:
                raise ValueError('Tool SFT requires a valid gold target at the expected stage')
            if text not in self._tool_sft_token_cache:
                ids = tokenizer.encode(text, add_special_tokens=False)
                if not ids or ids[-1] != self.eos_token_id:
                    ids = ids+[self.eos_token_id]
                self._tool_sft_token_cache[text] = ids
            targets.append(self._tool_sft_token_cache[text])
        width = max(1, max(map(len, targets), default=0))
        device = result['prompt_ids'].device
        ids = torch.full((len(targets), width), self.pad_token_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for index, target in enumerate(targets):
            if target:
                ids[index, :len(target)] = torch.tensor(target, device=device)
                mask[index, :len(target)] = 1
        result['tool_sft_ids'], result['tool_sft_mask'] = ids, mask

    def _tool_sft_loss(self, model, inputs):
        mask = inputs['tool_sft_mask']
        has_tools = mask.any().to(dtype=torch.int64)
        if torch.distributed.is_initialized():
            # ZeRO-3 needs the same forward-call schedule on every rank, even
            # when a future mixed generation batch puts tool rows on one rank.
            torch.distributed.all_reduce(has_tools, op=torch.distributed.ReduceOp.MAX)
        if not has_tools.item():
            return inputs['prompt_ids'].new_zeros((), dtype=torch.float32)
        ids = torch.cat((inputs['prompt_ids'], inputs['tool_sft_ids']), dim=1)
        attention = torch.cat((inputs['prompt_mask'], mask), dim=1)
        visual_inputs = {key:inputs.get(key) for key in ('pixel_values', 'image_grid_thw', 'num_images',
            'pixel_attention_mask', 'image_sizes', 'token_type_ids')}
        if visual_inputs['token_type_ids'] is not None:
            visual_inputs['token_type_ids'] = torch.cat((
                visual_inputs['token_type_ids'][:, :inputs['prompt_ids'].shape[1]],
                torch.zeros_like(inputs['tool_sft_ids'])), dim=1)
        previous_temperature = self.temperature
        try:
            self.temperature = 1.0  # Teacher cross-entropy uses untempered logits.
            logps, _ = self._get_per_token_logps_and_entropies(
                model, ids, attention, inputs['tool_sft_ids'].shape[1],
                batch_size=self.args.per_device_train_batch_size,
                **visual_inputs)
        finally:
            self.temperature = previous_temperature
        # Answer rows have an all-zero mask. Average across all completions so
        # lambda is the coefficient of 1[tool row] * gold-token cross-entropy.
        return (-(logps*mask).sum(-1)/mask.sum(-1).clamp(min=1)).mean()

    def _compute_loss(self, model, inputs):
        grpo = super()._compute_loss(model, inputs)
        coefficient = getattr(self, 'tool_sft_coef', 0)
        if coefficient == 0:
            return grpo
        sft = self._tool_sft_loss(model, inputs)
        accumulation = self.current_gradient_accumulation_steps
        fraction = inputs['tool_sft_mask'].any(dim=1).float().mean()
        values = torch.stack((grpo.detach()*accumulation, sft.detach(), fraction))
        values = self.accelerator.gather(values).reshape(-1, 3).mean(0).cpu().tolist()
        mode = 'train' if self.model.training else 'eval'
        for key, value in zip(('loss/grpo', 'loss/tool_sft', 'tool_sft/fraction'), values):
            self._metrics[mode][key].append(value)
        self._metrics[mode]['loss/tool_sft_weighted'].append(coefficient*values[1])
        if values[2] > 0:
            self._metrics[mode]['loss/tool_sft_on_tool'].append(values[1]/values[2])
        return grpo+coefficient*sft/accumulation

    def log(self, logs, start_time=None):
        super().log(logs, start_time)
        if getattr(self, 'completion_journal', None) is not None and self.accelerator.is_main_process:
            self.completion_journal.append('training-metrics.jsonl', [dict(
                session=self.completion_journal.session, **self.state.log_history[-1])])

    def _get_train_sampler(self, dataset=None):
        return EpochRepeatSampler(
            data_source=self.train_dataset if dataset is None else dataset,
            mini_repeat_count=self.num_generations,
            batch_size=self.args.generation_batch_size // self.num_generations,
            repeat_count=self.num_iterations * self.args.steps_per_generation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
        )


def reference_config(config, model_config):
    """Reference inference must not inherit the policy's Adam optimizer."""
    result = deepcopy(config)
    result.pop("optimizer", None)
    result.pop("scheduler", None)
    zero = result["zero_optimization"]
    zero.pop("offload_optimizer", None)
    if zero.get("stage") != 3:
        # A frozen reference has no optimizer/gradients to partition under
        # ZeRO-2. Drop the policy's bucket/offload fields altogether: unresolved
        # "auto" fields are still validated by DeepSpeed even at stage zero.
        result["zero_optimization"] = {"stage": 0}
    else:
        text = getattr(model_config, "text_config", model_config)
        hidden = text.hidden_size
        for key, value in dict(reduce_bucket_size=hidden * hidden,
                               orchestrator_prefetch_bucket_size=int(.9 * hidden * hidden),
                               orchestrator_param_persistence_threshold=10 * hidden).items():
            if zero.get(key) == "auto":
                zero[key] = value
    return result


def prepare_reference(model, accelerator):
    import deepspeed
    config = reference_config(accelerator.state.deepspeed_plugin.deepspeed_config, model.config)
    model.requires_grad_(False)
    engine, *_ = deepspeed.initialize(model=model, config=config)
    engine.eval()
    return engine


@contextmanager
def reference_initialization():
    """Patch only constructor-time reference preparation; leave loss untouched.

    TRL 0.24.0 copies policy optimizer settings into reference initialization,
    and looks only for a top-level hidden_size when resolving ZeRO buckets.
    Qwen3-VL keeps hidden_size under text_config. Restore the original helper
    immediately after construction. Each distributed rank is a separate process.
    """
    import trl
    import trl.trainer.grpo_trainer as module
    if trl.__version__ != "0.24.0":
        raise RuntimeError("Use the pinned requirements-rl.txt stack before training")
    original = module.prepare_deepspeed
    module.prepare_deepspeed = prepare_reference
    try:
        yield
    finally:
        module.prepare_deepspeed = original
