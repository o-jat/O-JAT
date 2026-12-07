# Source provenance

Root data generation and evaluation sources were copied from the working O-VAD
checkout. Source hashes before packaging are recorded in `import.json`.
`training_eval/` originated from the November 21 SFT/RL transfer and now uses
O-JAT tool names. Its current `SHA256SUMS` verifies the maintained bundle;
collection and import manifests retain the historical source hashes.

The root CLI/configuration, portable video judge, documentation, and tests added
for this repository are maintained alongside the adapted deployment sources.
Documentation was translated into English after import; import hashes identify
the original input files.
`docs/SOURCE_README.md`, `docs/TEXT_JUDGE_REFERENCE.md`, and
`eval/judge_five_cases_reference.py` retain historical context and may reference
results/media not distributed here. Use the root README for supported commands.

Original O-VAD license is in `LICENSE`. Vendored dependencies retain their own
licenses. Ego4D access and media are supplied separately under their original terms.
