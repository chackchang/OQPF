# OQ-PF: Observation-Quality-Aware Probabilistic Patch Fusion

Research code for RGB–point cloud defect segmentation. The method is described
in the OQ-PF method draft: `../../teacher_slot_paper/oqpf_method.pdf`.

The RGB encoder (DINO ViT-B/8), point encoder (Point-MAE / Point-BERT), and
Point Feature Alignment (PFA) follow M3DM (Wang et al., CVPR 2023, MIT).
M3DM's memory-bank decision layer and UFF are deliberately not part of this
repository; OQ-PF replaces them with a single probabilistic patch-fusion block.

![OQ-PF-B architecture](docs/assets/oqpf_b_architecture_v2.webp)

*Architecture of the locked OQ-PF-B model (experiment B, `none-point-private`
branch). The point-private stream is pruned; image and point shared posteriors
are fused by the quality-aware gPoE, and the 3D head receives PFA/geometry
features plus a gated bilinear sample of the high-resolution 2D feature.*

## Qualitative results

Each row is `RGB | GT | Prediction | Overlay`.

**Validation split — image head (r5, suppress=0)**

![OQ-PF validation image head](docs/results/val_r5_img_head.webp)

**Validation split — point head projected to 2D (r5)**

![OQ-PF validation point head](docs/results/val_r5_pt_head.webp)

## Fusion Strategy Analysis

![Quality-Aware gPoE Dynamic Modulation and Spatial Adaptation](docs/assets/paper_gpoe_proof_r5.webp)

**Architecture Design & Dynamic Modulation Analysis:**
- **Quality-Conditioned Variance Scaling (Panel A):** Across 9,898 validation foreground tokens, the r5 quality-aware point posterior couples its variance \(\varsigma_P\) to geometric degradation \(s_P\) (\(r = +0.78\), versus \(+0.62\) for the learned-variance baseline), preventing unconstrained variance inflation and keeping uncertainty calibrated in sparse or noisy 3D regions.
- **Adaptive Cross-Modal Reweighting & Decoupled Private Gating (Panel B):** The quality-conditioned gPoE makes the point weight \(w_P\) strongly anti-correlated with \(s_P\) (\(r = -0.78\), versus \(-0.42\) for the static baseline), smoothly shifting reliance from 3D points toward RGB features as geometric quality degrades. The image-private gate \(g_I\) stays conservative and largely decoupled from \(s_P\) (\(r = -0.14\), versus \(+0.01\) for the baseline), supplying surface texture without amplifying specular highlight artifacts.
- **Full-Space Posterior Shift & Spatial Adaptation (Panels C–F):** Projected onto the 128-D bimodal disagreement axis, the fused Gaussian posterior sharpens and aligns with the high-precision 3D modality on clean surfaces (Panel C) while broadening its uncertainty bound under degradation (Panel D). Spatial heatmaps on `frame_0028` (Panels E–F) further confirm that r5 dynamically lowers \(w_P\) along specular/sparse bead boundaries (high \(s_P\)), whereas the baseline remains nearly uniform.

## Layout

```
.
├── oqpf/                  # ★ all model code: this is the method
│   ├── backbones.py       # DINO ViT-B/8 + Point-MAE/Point-BERT point backbone
│   ├── pointnet2_utils.py # point interpolation helpers used by PFA
│   ├── point_ops.py       # kNN helpers + point feature propagation
│   ├── pfa.py             # PFA: group features -> per-point aligned features
│   ├── quality.py         # native patch points -> r_P = [density, hole, residual]
│   ├── vae.py             # per-modality shared-feature VAE (encoder/decoder)
│   ├── native_adapter.py  # native 8x8 tokens + point aggregation + r_P/s_P
│   ├── local_mix.py       # sparse 3x3/5x5 token context
│   ├── native_fusion.py   # per-token shared/private, gPoE, 8x8 head
│   └── native_losses.py   # token-masked losses
├── dataset/               # native-resolution WAAM data
│   ├── classes.py         # class ids / names / colours
│   ├── native_dataset.py  # RGB patches + sparse points + per-bead ROIs
│   ├── native_roi.py      # 8x8 grid, ROI instances, point-token mapping
│   └── labelme.py         # labelme JSON -> label map
├── scripts/               # entry points (train / infer / dataset build)
│   ├── build_aligned_sample.py
│   ├── train.py           # native training / evaluation
│   └── infer.py           # native per-ROI inference
├── utils/                 # daily visualisation tools + shared helpers
│   ├── visualize_infer_output.py / visualize_point_pred.py / visualize_label.py
│   ├── make_val_contact_sheet.py / split_vis_summary.py
│   ├── paper_analysis/    # paper_gpoe_proof, visualize_distribution, gpoe_diagnostics,
│   │                      # badcase_report, eval_point_detail, branch/modality ablation
│   ├── legacy/            # gpoe_mechanism_plot, paper_stats, paper_image,
│   │                      # aggregate_val_scorecard, visualize_instances
│   └── model_utils.py / point_rgb_transpose.py
├── tests/cpu_shims/       # CPU stand-ins for pointnet2_ops / knn_cuda
├── configs/
│   ├── oqpf.yaml          # all training / evaluation hyperparameters
│   └── classes.yaml       # class definition
├── docs/OQPF.md           # data flow and caveats
├── requirements.txt
└── LICENSE
```

## Environment

The full pipeline needs PyTorch + CUDA, the `pointnet2_ops` and `knn_cuda`
extensions, and the DINO / Point-MAE checkpoints under `checkpoints/`.

## Real training

The backbone path needs PyTorch + CUDA, the `pointnet2_ops` and `knn_cuda`
extensions, and the DINO / Point-MAE checkpoints under `checkpoints/`.

- RGB: by default timm downloads the `vit_base_patch8_224_dino` weights. For a
  manual download (timm state_dict, `.safetensors`, or the official DINO
  `dino_vitbase8_pretrain.pth`), pass
  `--rgb-ckpt checkpoints/<file>`; the loader extracts `state_dict`/`model` and
  strips `module.`/`backbone.` prefixes.
- Point: the backbone is implemented in `oqpf/backbones.py` but is designed to
  load the Point-MAE/Point-BERT weights. Without them, use
  `--no-point-pretrained --finetune-point-blocks 12 --finetune-point-stem` to
  train it from scratch (otherwise the warning reports that most random
  parameters are frozen).

Native data layout (`scripts/build_aligned_sample.py`):

```
<data-root>/<split>/<sample_id>/
    rgb.png          # original resolution, e.g. 4096x3120
    img_label.png    # labelme labels at original resolution
    pt_label.png     # point labels at original resolution
    label.png        # union labels (image base + point foreground overlay)
    points.npz       # xyz, uv, label, point_token (sparse cloud)
    roi.npz          # union RoI coords + masks (fallback when rois.npz is absent)
    rois.npz         # per-bead roi_id map, coords, token_roi, masks
    meta.json        # width/height/patch_size/grid/roi_dilate/roi_instances
```

With `roi_mode: per_instance` (default), one frame with K beads yields K
training items `(frame, roi_id)`.  Each token has exactly one `roi_id`; dilated
context is assigned to the nearest bead so ROIs never duplicate tokens.
`NativePatchDataset` keeps an LRU cache of the native RGB/labels/points/ROIs so
switching ROIs of the same frame does not re-decode the 4096x3120 PNG.

The native pipeline does **not** resize the image.  RGB is split into
`8x8` patches at the original resolution, the point cloud is projected into
the same native pixels, and only Label/RoI patches enter the token sequence.

Set `data_root`, `patch_size`, `roi_dilate`, `max_tokens`, `max_points` and the
model/loss values in [`configs/oqpf.yaml`](configs/oqpf.yaml). Classes and their
ids/colors/source mappings live in
[`configs/classes.yaml`](configs/classes.yaml); `num_classes` is derived from
it. Then:

```bash
python scripts/train.py
```

CLI flags override the config:

```bash
python scripts/train.py --classes configs/classes.yaml --latent 64 --use-gate
```

Evaluate a checkpoint:

```bash
python scripts/train.py --eval-only --resume checkpoints/oqpf/best.pt
```

The native pipeline uses one sample per step (`batch_size: 1`); the point
branch is per-sample because FPS/kNN do not support padded point sets yet.
Per step: native patch extraction → DINO tokens + Point-MAE per-point features
→ token aggregation → shared/private VAE → gPoE → per-token `8x8` head. The RGB
backbone is frozen, the last `--finetune-point-blocks` point-transformer blocks
use `--point-lr`, and the fusion uses `--lr`. `--use-gate` enables the gPoE gate
ablation; the default is the paper's `alpha=1` precision-weighted product.
See [`docs/OQPF.md`](docs/OQPF.md) for the data flow and known caveats.

## Native 8x8 token pipeline

- **grid**: `Gy = H/8`, `Gx = W/8` (e.g. `512x390` for `4096x3120`); no resize.
- **RoI**: primary-class (bead) connected components define instances; touching
  defects merge into the bead, standalone defects become their own ROI;
  context is dilated by `roi_dilate` patches and assigned uniquely.
- **position encoding**: the pretrained DINO `28x28` grid is sampled at each
  token's global normalized coordinate with bicubic interpolation; this is
  equivalent to interpolating the full `Gy x Gx` map, but memory-efficient.
- **point matching**: every point is projected to native raw pixels
  `(u,v)`, assigned to patch `(v//8, u//8)`, and mapped to the local token
  index. Point features are aggregated per token; tokens without points get
  zero point features and `T_P = 0` in gPoE.
- **local context**: separate sparse radii for RGB and point tokens
  (`local_radius_rgb: 1`, `local_radius_point: 2`); point `r_P/s_P` is
  computed over a `quality_radius: 1` (3x3 token) neighbourhood so a sparse
  8x8 token is not plane-fitted from only 3 points.
- **image head**: predicts 64 pixel logits per token, directly reshaping to
  `[N,C,8,8]`; there is no 224 upsampling decoder.
- **inference**: `per_instance` mode predicts each `rois.npz` entry and stitches
  into the native canvas; without labels it falls back to a point-cloud height
  mask.  Evaluation reports both ROI-level mIoU and frame-level stitched mIoU.

Dataset building:

```bash
python scripts/build_aligned_sample.py \
  --points "...RTPointCloud.txt" --labels "...RTPointCloud.txt" --label-column 6 \
  --rgb "...SaveImage.png" --labelme "...SaveImage.json" \
  --calib alignment_test/calib.npz --calib-map alignment_test/calib_map.npy \
  --out-dir datasets/waam_official/train/frame_0001
```

## Credits

Backbones and PFA follow M3DM (Wang et al., CVPR 2023, MIT License). See
[`LICENSE`](LICENSE).
