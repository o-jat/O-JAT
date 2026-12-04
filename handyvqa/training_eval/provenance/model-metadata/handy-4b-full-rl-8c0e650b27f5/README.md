---
library_name: transformers
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3-VL-4B-Instruct
tags:
- handyvqa
- reinforcement-learning
- grpo
- trl
---

# HanDyVQA Qwen3-VL-4B after RL

The main branch contains the **completed 4B RL model**, uploaded here at the owner's request.
It was initialized from the custom HanDyVQA 4B SFT export and trained with GRPO
for one epoch, completing 118 optimizer steps on November 12, 2026.

The preceding SFT model is retained in repository history at
[`703334baf8495edec4908e8607c172eba5508d3a`](https://huggingface.co/Joshkn/handy-4b-sft/tree/703334baf8495edec4908e8607c172eba5508d3a).

This export includes full model weights, tokenizer, chat template, processor and
`gu_sft_config.json` visual preprocessing settings. Use the HanDyVQA evaluation
pipeline and its recognition/caption/tracking tools for the original evaluation protocol.
The RL judge scores final-answer reports; it is not used for tool turns.

Training stack: TRL 0.24.0, Transformers 4.57.1, PyTorch 2.8.0.
Training completion does not establish evaluation accuracy; no new evaluation score is claimed here.
