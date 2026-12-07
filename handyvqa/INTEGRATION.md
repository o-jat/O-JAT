# HandyVQA in O-JAT

HandyVQA uses O-JAT tool names `segment`, `narrate`, and `track`, with tool enhancement, orchestrator enhancement, and orchestrator RL terminology. All running instructions are in the [root README](../README.md#handyvqa).

The teacher pipeline and independently deployed training/evaluation packages use separate environments. `training_eval/scripts/prepare_transfer.py` creates a fresh working copy, relocates paths, and normalizes captured legacy tool prompts and trajectories. Published checkpoint IDs and historical provenance retain their original names. Source notices and third-party licenses remain at their existing paths.
