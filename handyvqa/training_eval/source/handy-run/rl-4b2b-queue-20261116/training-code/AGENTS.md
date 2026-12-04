# User requirements for submitted jobs

- Submitted Slurm jobs must run the requested production training or evaluation only. Do not add smoke tests, synthetic reports, artificial scoring gates, CUDA test kernels, or extra test inference to a submitted job.
- Code checks, when necessary, run locally on CPU outside submitted jobs. Do not submit GPU pilots unless the user explicitly asks for them.
- Monitor actual task results and checkpoints. Conditions for cancelling competing jobs must use actual requested training/evaluation work, without injecting test samples.
- Preserve the user's judge rubric and reward equations. The RL judge scores real final-answer reports against the supplied correct option; it is not called for tool turns.

- Keep every submitted RL candidate queued and eligible; do not hold competitors when one is submitted or starts. Cancel competing routes only after successful actual training is verified. Do not temporarily hold jobs for code checks.
