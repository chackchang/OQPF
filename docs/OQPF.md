# Pure dual-stream U-Net — data flow

This repository implements one model: `oqpf.native_fusion.PureDualUNet`.

## Per-sample flow

```
rgb_patches [N,3,8,8] ──fold──> rgb_crop [3,H_roi,W_roi]
DINO tokens [N,768] ──scatter──> dino_1_8 [768,H/8,W/8]
Point-MAE tokens [N,1152] ──scatter──> pt_mae_1_8
point_geom [P,10] + point_uv ──rasterise──> pt_geom_1x [10,H,W]
r_P [N,3] + has_point [N,1] ──scatter──> quality_map_1_8 [4,H/8,W/8]
```

The RGB and point streams share four encoder stages (`32, 64, 128, 256`).
At each stage, the quality map produces a sigmoid gate; the point features are
multiplied by that gate and concatenated with the RGB features before a 1x1
convolution.  The 1/8x fused feature feeds a 32-D global style CVAE.  A
zero-initialized FiLM U-Net decodes back to `[1,32,H_roi,W_roi]`; the image
head classifies pixels and a grid-sampled point head classifies the cloud.

## Losses

- `loss_seg`: image and point cross-entropy + Dice.
- `loss_quality`: predicted point quality vs. observed `s_P`.
- `loss_kl_style`: posterior-to-prior style KL with warm-up.

## Training

`scripts/train.py` uses `PureDualUNetLoss`; `scripts/infer.py` runs one RoI at a
time and supports `--num-samples` for prior style sampling.