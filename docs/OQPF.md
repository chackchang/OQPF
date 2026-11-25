# OQ-PF — data flow and implementation notes

This repository implements the OQ-PF method draft
(`teacher_slot_paper/oqpf_method.pdf`) on the M3DM backbones and Point Feature
Alignment (PFA). M3DM's memory-bank decision layer, DLF, and UFF are not
included.

## Modules

- `oqpf/backbones.py` — DINO ViT-B/8 RGB backbone + Point-MAE/Point-BERT point
  backbone + FPS/kNN grouping.
- `oqpf/pfa.py` — PFA: group features interpolated back to every point. The RGB
  backbone is frozen; the last `finetune_point_blocks` transformer blocks of the
  point backbone are trainable (`finetune_point_blocks=2` by default, `0` to
  reproduce fully frozen M3DM features).
- `oqpf/quality.py` — per-patch observation quality
  `r_P = [density, hole fraction, plane-fit residual]` and its fixed-weight
  reduction `s_P = w^T r_P`.
- `oqpf/vae.py` — per-modality shared-feature VAE, following the
  shared/private multimodal VAE of Martens & Yau: one encoder/decoder per
  modality, `mu/log_sigma` split, the image uses a diagonal Gaussian, the point
  uses a mean plus quality-derived scalar variance. Encoder and decoder are the
  reference's two-layer MLPs (`hidden=128`, LeakyReLU). Private features stay
  deterministic and are not part of the VAE.
- `oqpf/native_adapter.py` — native RGB patches + projected points → per-token
  RGB/point features, point→token indices, `r_P`/`s_P`, and the token masks.
- `oqpf/native_fusion.py` — OQ-PF block: shared/private heads, image and point
  posteriors, quality-calibrated point variance, gPoE, private gated residual,
  8×8 image head and per-point head.
- `oqpf/point_ops.py` — kNN helpers and point feature propagation shared by the
  native point head.
- `oqpf/native_losses.py` — `L_seg`, `L_cal`, `L_KL`, `L_quality`, `L_priv`,
  `L_align`. `L_cal` reconstructs **each** shared feature from its own VAE
  posterior mean: `||S_I - Dec_I(mu_I)||^2 + ||S_P - Dec_P(mu_P)||^2`, and the
  two terms are computed and logged separately (`cal_img`, `cal_pt`).
  `L_quality` is the only term that uses the observed `s_P`.

`data/` holds raw captures; `scripts/` holds the entry points
(`train.py`, `infer.py`, `build_aligned_sample.py`); `utils/` holds analysis,
ablation and visualisation helpers. They contain no method logic.

## Data flow

```
Native patches (no resize) + point projection
  rgb_patches [B,N,3,8,8], patch_coords [B,N,2], points [N_pts,3]
        │  NativeAdapter (oqpf/native_adapter.py)
        │  DINO patch_embed + global-normalized 28x28 position sampling
        │  masked DINO blocks (CLS + RoI tokens)
        ▼
  rgb_tokens [B,N,768]
  Point-MAE(points) -> interpolated_pc [1,1152,N_pts]
        │  aggregate by point_token
        ▼
  pt_tokens [B,N,1152], token_has_point [B,N]
  r_P [B,N,3], s_P = w^T r_P [B,N,1]      (native 8x8 patch points)
        │  TokenOQPFFusionBlock (oqpf/native_fusion.py)
        │  optional sparse local mix -> shared/private
        ▼
  S_I,P_I,S_P,P_P -> q_I=N(mu_I,Sigma_I), q_P=N(mu_P,varsigma_P)
  gPoE: Lambda=sum alpha_i T_i, mu=Lambda^-1 sum alpha_i T_i mu_i
  h=mu (inference) / h=mu+sqrt(Sigma)*eps (training)
  F=Dec(h)+g*P -> img_logits [B,N,C,8,8], pt_logits [B,N_pts,C]
  image head predicts the 64 pixels inside each 8x8 token directly
```

## Run

```bash
python scripts/train.py
python scripts/train.py --eval-only --resume checkpoints/oqpf/best.pt
python scripts/infer.py --checkpoint checkpoints/oqpf/best.pt \
    --sample-dir datasets/waam_official/val/frame_0019
```

`tests/cpu_shims` substitutes pure-torch versions of the `pointnet2_ops` and
`knn_cuda` kernels. This verifies shapes, devices and label alignment; it does
not indicate segmentation quality.

The real orchestration is `scripts/train.py`; it uses the loader in
`dataset/native_dataset.py`:

```
<data-root>/<split>/<sample_id>/
    rgb.png, img_label.png, pt_label.png, label.png   # native resolution
    points.npz                                        # xyz, uv, label, point_token
    roi.npz                                           # union RoI fallback
    rois.npz                                          # per-bead RoI instances
    meta.json
```

All hyperparameters live in `configs/oqpf.yaml`; CLI flags override them:

```bash
python scripts/train.py
python scripts/train.py --classes configs/classes.yaml --latent 64
python scripts/train.py --eval-only --resume checkpoints/oqpf/best.pt
```

Per step: `PatchFeatureExtractor` → `NativeAdapter` → `TokenOQPFFusionBlock` →
`TokenOQPFLoss`. Batch size is 1 because the point branch is per-sample. The
RGB backbone is frozen; the last `--finetune-point-blocks` point-transformer
blocks and the fusion are optimized with separate learning rates. The full
backbone path additionally needs PyTorch + CUDA, `pointnet2_ops`, `knn_cuda`,
and the DINO/Point-MAE checkpoints.

## Partial fine-tuning of the point backbone

The RGB backbone is `vit_base_patch8_224_dino` (patch 8, 768 channels, 28x28
pretrained position grid). Native `8x8` patches are embedded directly and the
position grid is sampled at each token's global coordinate. A manually
downloaded checkpoint can be passed with `rgb_ckpt_path` / `--rgb-ckpt`; it
accepts a plain state_dict, a timm `state_dict`, a `.safetensors` file, or the
official DINO `model` dict, and strips `module.`/`backbone.` prefixes. Do not
switch to patch 16 or ViT-S/8 without updating `rgb_dim` and the position
sampling code.

The point backbone is implemented in this repository, but it is the Point-MAE /
Point-BERT encoder and is meant to load the corresponding pretrained
checkpoint. `PatchFeatureExtractor(point_pretrained=True)` therefore requires
`point_ckpt_path` to exist and reports missing/unexpected keys when loading.

`PatchFeatureExtractor(finetune_point_blocks=2)` freezes the RGB backbone and
all point-backbone parameters except the last two transformer blocks and the
final LayerNorm. The frozen encoder stays in `eval()` so BatchNorm statistics do
not drift. Use `extractor.set_point_finetune(n, include_stem=False)` to change
this at runtime; `n=0` returns to fully frozen features.

If the checkpoint is unavailable, train from scratch with
`point_pretrained=False`, `finetune_point_blocks=12` and
`finetune_point_stem=True`; otherwise a warning is printed because most of the
randomly initialised backbone would never receive gradients.

With `n > 0` the feature maps are kept on the input device so gradients reach
the fusion block. Note that `interpolated_pc` has shape `[B, 1152, N]`; for a
dense organized cloud this can be the dominant activation, so batch size 1 (as
in the original M3DM loader) is the practical starting point.

## Known caveats

1. **Task mismatch**: M3DM is anomaly detection (binary). The current dataset
   masks are anomaly masks, not multi-class defect labels. For the segmentation
   paper, add a multi-class dataset (WAAM) and list the classes in
   `configs/classes.yaml`; `num_classes` is derived from that file.
2. **Organized point cloud**: PFA assumes an organized point cloud aligned with
   the image (MVTec format). For WAAM, project the raw point cloud into the
   image plane (calibrated) or build an organized depth map.
3. **Batch size**: `backbones.py` previously hard-coded batch=1 in
   `forward_rgb_features`; it is now `reshape(x.shape[0], ...)`, but the
   original dataset is single-sample, so a batched loader is still needed.
4. **Patch stride**: the native grid is `H/8 × W/8` (e.g. 512×390) with
   stride 8. If the patch size changes, update the grid and point→patch mapping
   in `dataset/native_roi.py` and `oqpf/native_adapter.py` together.
5. **Quality vector**: `oqpf/quality.py` groups the *native* 3D points by patch
   and computes `r_P = [density, hole fraction, plane residual]`, then
   `s_P = w^T r_P` with fixed weights `(-1, 1, 1)`.
   - `density` = points in the patch / expected points of a full patch.
   - `hole` = `1 - occupied local pixels / patch_area`; a local pixel counts
     once even if several native points project onto it.
   - `residual` = `sqrt(lambda_min) / rms_radius` of the patch PCA fit; patches
     with fewer than 3 points get 1.0.

   The native pipeline keeps the cloud at its original resolution; no 224
   resampling is involved. `s_P` is a passthrough: the fusion computes with
   the predicted `s_hat` only (variance and point gate), and `s_P` reaches
   `L_quality` through the output dict.
6. **Naming**: the code calls the fusion `gPoE`; the method draft also uses the
   name CMDF for the same generalized product of experts. Keep one name in the
   final paper.
