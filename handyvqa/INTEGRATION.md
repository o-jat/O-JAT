# HandyVQA in O-JAT

This directory contains an independent snapshot of
[handyvqa-ovad-pipeline](https://github.com/Lewis-cpu-dev/handyvqa-ovad-pipeline)
at commit `91042b524214142f221c2506c2b1ce8a3d740287`.
All tracked source files and their executable permissions are preserved. This
document is the only addition to that snapshot.

O-JAT's existing files, PhysAD commands, dependencies, and tool architecture are
unchanged. The root README describes the original O-JAT entrypoints; the HandyVQA
workflow is available independently here. It is not connected to the root
training or inference entrypoints.

## Run the pipeline

From the O-JAT repository root:

```bash
cd handyvqa
export REPO="$PWD"
```

Use a separate Linux/Python 3.11 environment and follow [docs/SETUP.md](docs/SETUP.md).
Do not install HandyVQA requirements into the O-JAT environment. Supply the
documented videos, weights, API credentials, and GPU environments separately.
After environment setup:

```bash
cp .env.example .env
# Fill in credentials locally; never commit .env.
python3 scripts/configure_distillation.py
```

The generator resolves paths relative to this directory and refuses to overwrite
an existing local configuration. Review the generated paths and GPU assignments.
Follow [README.md](README.md) for clipping, distillation, SFT synthesis, training,
evaluation, and judging. Run its repository-root commands from this directory;
`REPO` refers to `O-JAT/handyvqa`, not the outer O-JAT directory.

## Validate the snapshot

```bash
python3 -B -m unittest discover -s tests -v
(cd training_eval && sha256sum --quiet -c SHA256SUMS)
```

The training transfer remains immutable. Use its documented preparation script
to create a separate working directory. Licenses, source notices, and provenance
remain at their original relative paths. Local environments, credentials,
generated outputs, and Git metadata are not part of the imported snapshot.
