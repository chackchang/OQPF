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

Each row is `RGB | GT | Prediction | Overlay`. The top two frames were cropped
from both sheets.

**Validation split**

![OQ-PF validation results](docs/results/inference_comparison_baseline_mid_hybrid_v2.webp)

<!-- **Training split**

![OQ-PF training results](docs/results/overview_train_cropped.png) -->

## Fusion Strategy Analysis

![Quality-Aware gPoE Dynamic Modulation and Spatial Adaptation](docs/assets/paper_gpoe_proof_mid.webp)

**Architecture Design & Dynamic Modulation Analysis:**
- **Quality-Conditioned Variance Scaling (Panel A):** Across 15,260 valid foreground tokens, directly parameterizing the point posterior variance \(\varsigma_P\) via geometric degradation \(s_P\) (`mid`, \(r = +0.49\)) prevents the variance inflation observed when learning an unconstrained base variance (`hybrid_v2`, \(\varsigma_P \approx 0.75\)), ensuring reliable uncertainty calibration in sparse or noisy 3D regions.
- **Adaptive Cross-Modal Reweighting & Decoupled Private Gating (Panel B):** Compared to the static equal-weight baseline (`w_P` P10–P90 span of `0.033`), our dynamic `mid` configuration expands the effective point-weight span by nearly **3\(\times\)** (`0.099`, \(r = -0.33\)), smoothly shifting reliance from 3D points toward RGB features as geometric quality degrades, while improving core defect segmentation (`core3` mIoU from `0.5477` to `0.5566`). Meanwhile, the image-private gate \(g_I\) maintains a conservative, decoupled activation (\(r = -0.26\), mean `0.352`), supplying surface texture without amplifying specular highlight artifacts.
- **Full-Space Posterior Shift & Spatial Adaptation (Panels C–F):** Projected onto the 128-D bimodal disagreement axis, the fused Gaussian posterior sharpens and aligns with the high-precision 3D modality on clean surfaces (Panel C) while broadening its uncertainty bound under degradation (Panel D). Spatial heatmaps on `frame_0007` (Panels E–F) further confirm that `mid` dynamically lowers \(w_P\) along specular/sparse bead boundaries (high \(s_P\)), whereas `baseline` and `hybrid_v2` remain nearly uniform.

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
├── utils/                 # analysis, ablation and visualisation helpers
│   ├── paper_stats.py / badcase_report.py
│   ├── branch_ablation.py / modality_ablation.py
│   ├── model_utils.py / split_vis_summary.py
│   └── visualize_*.py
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
