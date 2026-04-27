# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

UltraShape 1.0 is a two-stage 3D diffusion framework for high-fidelity geometry refinement. It takes a coarse mesh (typically from Hunyuan3D-2.1) plus a single input image, and outputs a refined high-fidelity mesh. The pipeline uses a ShapeVAE to compress geometry into latent tokens, then a RefineDiT (diffusion transformer) conditioned on DINO v2 image features to denoise them.

## Commands

**Inference:**
```bash
bash scripts/run.sh
# or directly:
python scripts/infer_dit_refine.py --config configs/infer_dit_refine.yaml
```

**Interactive UI:**
```bash
python scripts/gradio_app.py
```

**Training (multi-node DeepSpeed):**
```bash
bash train.sh [node_idx]
```

**Data preprocessing (point cloud sampling from meshes):**
```bash
python scripts/sampling.py
```

**No test suite exists** in this repo.

## Architecture

The pipeline is orchestrated by `ultrashape/pipelines.py` (`UltraShapePipeline`). The three major model components are:

1. **ShapeVAE** (`ultrashape/models/autoencoders/`) — encodes mesh surfaces (sampled as point clouds) into ~32K latent tokens, and decodes them back to geometry. Supports configurable `num_latents` and `chunk_size` for memory control.

2. **RefineDiT** (`ultrashape/models/denoisers/`) — a Diffusion Transformer with MoE (Mixture of Experts) layers. Takes noisy latent tokens + voxel positional encodings (RoPE on a 128³ grid) + DINO image features. Depth 21 layers in the default config.

3. **Image Conditioner** (`ultrashape/models/conditioner_mask.py`) — wraps DINO v2 to extract per-image features used to condition the DiT.

Supporting modules:
- `ultrashape/diffusion/` — flow-matching transport and Euler integration (not DDPM)
- `ultrashape/schedulers.py` — `FlowMatchEulerDiscreteScheduler`
- `ultrashape/postprocessors.py` — mesh cleanup after decoding (floater removal, face reduction via pymeshlab)
- `ultrashape/preprocessors.py` — input image preprocessing (resize, normalize, background removal)
- `ultrashape/surface_loaders.py` — mesh I/O and point cloud sampling

Data flow: image → DINO features; coarse mesh → point cloud → VAE latents → DiT denoising (conditioned on image + voxel RoPE) → VAE decode → postprocessed mesh.

## Configuration

All hyperparameters and model instantiation live in YAML configs under `configs/`:
- `infer_dit_refine.yaml` — inference pipeline (32K tokens, 128³ voxel grid)
- `train_dit_refine.yaml` — DiT training
- `train_vae_refine.yaml` — VAE training

The configs use structured instantiation (class paths + init args) compatible with PyTorch Lightning's `LightningCLI` pattern called from `main.py`.

## Key Dependencies

Flash attention is intentionally **not used** in this fork. The repo uses standard PyTorch attention instead. Other heavy dependencies: `deepspeed`, `diffusers`, `transformers`, `timm`, `pytorch3d`, `pymeshlab`, `trimesh`.

## Multi-GPU / Low-VRAM Notes

- Training uses DeepSpeed (configured in `train.sh`).
- Inference supports CPU offloading; `num_latents` and `chunk_size` in the VAE can be reduced to lower VRAM usage.
- Voxel conditioning supports multi-resolution inference (see `scripts/infer_dit_refine.py`).
