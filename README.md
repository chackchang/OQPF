# OQ-PF: Quality-Guided Dual-Stream U-Net

Research code for RGB–point-cloud defect segmentation on native-resolution
WAAM captures. This branch contains a single model: a symmetric two-stream
U-Net with deterministic point-quality gating and a global boundary-style CVAE.

## Architecture

<p align="center">
  <img src="docs/assets/unet.jpg" alt="OQ-PF model architecture" width="100%">
</p>

<p align="center"><em>Figure 1. Quality-guided dual-stream U-Net for native-resolution RGB–point-cloud defect segmentation.</em></p>

> Default configuration: `use_pt_feat=false`, `use_style=false`. Pass
> `--use-pt-feat` / `--use-style` to restore the v4 point-feature skip and
> Style-CVAE components.

1. **RoI alignment**
   - `rgb_patches` are folded into a native `1x` RoI image.
   - DINO tokens are scattered into a `1/8x` semantic grid.
   - Point-MAE tokens are scattered into a `1/8x` point grid.
   - Per-point geometry and UV are rasterised into a `1x` geometry map.
   - `r_P` + `has_point` form a four-channel point-quality map.

2. **Symmetric encoders**
   - RGB and point-geometry streams share the same four-level widths:
     `32 -> 64 -> 128 -> 256` at `1x, 1/2x, 1/4x, 1/8x`.
   - DINO and Point-MAE features are added at the `1/8x` level.

3. **Quality-guided fusion**
   - At every scale, a `1x1 Conv + Sigmoid` produces a spatial point gate.
   - The gate is hard-masked to zero where no point exists.
   - `Conv1x1(Concat[F_rgb, W_P * F_pt])` produces the fused skip feature.

4. **Global style CVAE + U-Net decoder**
   - A 32-D boundary-style latent is encoded from the `1/8x` fused bottleneck.
   - Training uses the posterior conditioned on dense labels.
   - Inference uses the prior; `--num-samples K` produces K samples,
     `img_probs_mc`, and a pixel uncertainty map.
   - A zero-initialized FiLM U-Net decodes `1/8x -> 1x` and outputs
     `[1, 32, H_roi, W_roi]` for the image and point heads.

5. **Loss**
   - `loss_seg`: image and point CE + Dice, with common:rare point sampling
     controlled by `pt_balance_ratio` and `pt_rare_classes`.
   - `loss_quality`: point-quality supervision.
   - `loss_kl_style`: posterior-to-prior style KL.

## Qualitative Results

Validation predictions from the no-style ablation checkpoint on held-out WAAM
frames. Colors: bead (gray), depression (red), spatter (blue), lack-of-fusion
(yellow).

### PT-Head

<p align="center">
  <img src="docs/assets/pthead_summary.jpg" alt="Point-head validation predictions" width="100%">
</p>

Point-head predictions are projected onto the native RGB frame at each point's
UV coordinate. Columns: RGB, GT Mask, Pred Mask, PT-Head prediction.

### RGB-Head

<p align="center">
  <img src="docs/assets/rgbhead_summary.jpg" alt="RGB-head validation predictions" width="100%">
</p>

Dense RGB-head prediction overlaid on the native RGB frame. Columns: RGB,
GT Mask, Pred Mask, RGB-Head prediction.

## Ablation: Local U-Net Stream

The full model keeps the 1x-1/4x local dual-stream U-Net. The token-only
variant removes `rgb_encoder`, `pt_encoder`, `fuse_convs`, `bottleneck_aspp`
and the decoder, and predicts the mask directly from the fused 1/8x token
features followed by 8x bilinear upsampling (`--no-use-local-unet`).

<p align="center">
  <img src="docs/assets/ablation_local_unet_val.jpg" alt="Local U-Net ablation on validation frames" width="100%">
</p>

<p align="center"><em>Figure 2. Validation comparison on four held-out WAAM frames. Columns: RGB, ground truth mask, token-only mask, full dual-stream mask, and the full mask overlaid on the RGB frame. Colors: bead (gray), depression (red), spatter (blue), lack-of-fusion (yellow).</em></p>

| Metric (val) | Full dual-stream | Token-only | Delta |
|---|---|---|---|
| defect_miou | **0.5411** | 0.4969 | -0.0442 |
| fg_miou | **0.5025** | 0.4710 | -0.0315 |
| depression img / pt IoU | **0.5125 / 0.5150** | 0.4841 / 0.4891 | -0.0284 / -0.0259 |
| lack-of-fusion img / pt IoU | **0.5851 / 0.6250** | 0.5198 / 0.5221 | -0.0653 / -0.1029 |
| bead img / pt IoU | **0.8918 / 0.8909** | 0.8753 / 0.8776 | -0.0165 / -0.0133 |
| image mIoU | **0.5977** | 0.5756 | -0.0221 |
| point mIoU | **0.5897** | 0.5528 | -0.0369 |
| mean mIoU | **0.5937** | 0.5642 | -0.0295 |

Both rows use the EMA checkpoints (`best_defect_ema.pt`). The full model was
resumed to 50 epochs (best epoch 33); token-only was stopped at epoch 34
(best epoch 32). The local streams contribute most to depression and
point-head lack-of-fusion, where fine boundaries and small defects are lost
by 8x upsampling of the 1/8x token grid.

## Layout

```
oqpf/
  native_adapter.py   # DINO/Point-MAE tokens, point geometry, r_P/s_P
  native_fusion.py    # PureDualUNet: dual encoders + quality gate + style U-Net
  native_losses.py    # PureDualUNetLoss
dataset/              # native sample loading and synchronized augmentation
scripts/
  train.py            # training / evaluation
  infer.py            # per-RoI inference
  train_unsup.py      # unsupervised reconstruction training
  eval_unsup.py       # unsupervised reconstruction evaluation
utils/tools/
  build_aligned_sample.py
  build_board_dataset.py
  eval_quantitative.py
  export_waam3d_benchmark.py
  bench_unet_speed.py
tests/
  test_pure_dual_unet.py
utils/                # visualization and data-preparation helpers
configs/
  oqpf.yaml
  classes.yaml
```

## Training

```bash
python scripts/train.py --config configs/oqpf.yaml \
  --data-root datasets/waam_r8 --train-split train --val-split val \
  --epochs 60 --seed 2026 --augment \
  --out-dir checkpoints/oqpf_pure_dual
```

Validation with multiple style samples:

```bash
python scripts/train.py --eval-only --resume checkpoints/oqpf_pure_dual/best.pt \
  --data-root datasets/waam_r8 --val-split val --num-samples 8
```

Inference:

```bash
python scripts/infer.py \
  --checkpoint checkpoints/oqpf_pure_dual/best.pt \
  --sample-dir datasets/waam_r8/val/frame_0020 \
  --out pred.png --device cuda
```

## Unit tests

```bash
python -m unittest tests.test_pure_dual_unet -v
```

The tests cover training backward gradients, point-absence gate masking, and
multi-sample uncertainty inference.

## Credits

Backbones and PFA follow M3DM (Wang et al., CVPR 2023, MIT License). See
[`LICENSE`](LICENSE).