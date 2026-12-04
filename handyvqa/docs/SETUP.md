# Environment and assets

Keep API-distillation workers separate from SFT/RL training environments. The
captured API workers use torch 2.7 / CUDA 12.6; the training bundle uses torch 2.8.
Requirement inventories describe the source machine and are not portable lockfiles.

## API distillation workers

Use Python 3.11, a compatible CUDA compiler, and FFmpeg with libx264. From the
repository root, create two environments:

```bash
python3.11 -m venv .workers/sam3
python3.11 -m venv .workers/tubelet
.workers/sam3/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
  -r requirements/ovad-sam3.in openai pyyaml omegaconf scipy matplotlib tqdm imageio mediapy
.workers/tubelet/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
  -r requirements/ovad-tubelet.in openai
.workers/sam3/bin/pip install --no-build-isolation --no-deps -e thirdparty/sam3
.workers/tubelet/bin/pip install --no-build-isolation --no-deps -e thirdparty/detectron2
.workers/tubelet/bin/pip install --no-build-isolation --no-deps -e thirdparty/sam2
.workers/tubelet/bin/pip install --no-build-isolation --no-deps \
  thirdparty/Entity/Entityv2/CropFormer/mask2former/modeling/pixel_decoder/ops
```

Set `CUDA_HOME`, `CC`, `CXX`, and `TORCH_CUDA_ARCH_LIST` for the destination before
native builds. These commands require destination validation; native binaries are
not included. Source SAM3 and TubeletGraph use different NumPy versions.

Supply these weights under `_ckpts/`, or edit the generated local configuration:

- `sam3.pt`
- `sam2.1_hiera_large.pt`
- `CropFormer_hornet_3x_03823a.pth`
- `fcclip_cocopan.pth`
- `convnext_large_d_320.pt`

Run `scripts/configure_distillation.py`, review the generated paths, and use the
README's `--preflight` command before requesting API distillation. The current
configuration assigns SAM3 to GPU 0 and tracking to GPU 1.

The `.resolved.txt` files retain historical editable-install paths for provenance;
install from `.in` files and the vendored source paths above. The generic root
`requirements.txt` describes the original pipeline and should not be combined with
the SAM3 requirements because their NumPy pins differ.

## SFT, RL and policy evaluation

Follow `training_eval/README.md`, sections 3–7. Its `prepare_transfer.py` produces
a new working tree and relocates paths. Install training, policy inference, and
visual tools into its three separate environments. Copy complete model directories
and evaluation videos according to `training_eval/provenance/media-files.json`.
The supplied Slurm launchers retain historical cluster settings; review resource
assignments before adapting them to a different cluster.

## Judges and offline tests

The general judges need `openai`; the video judge also needs `opencv-python`.
Offline tests for root workers need the usual pipeline Python dependencies
(NumPy, Pillow, PyYAML, OpenCV, pycocotools, torch, omegaconf, openai). They can run
in the SAM3 environment after setup. FFmpeg-backed tests skip when FFmpeg is absent.
Use `.workers/sam3/bin/python` instead of `python3` in the README when the shell's
Python is outside that environment.
