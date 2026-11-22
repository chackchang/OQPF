"""Real training / evaluation orchestration for OQ-PF.

Native pipeline per sample (batch size 1; the point branch is per-sample)::

    native rgb_patches [N,3,8,8] + points [N_pts,3]
        -> PatchFeatureExtractor   (frozen RGB + partially unfrozen point MAE)
        -> NativeAdapter           (DINO tokens, point-token aggregation, r_P/s_P)
        -> TokenOQPFFusionBlock    (gPoE per token, 8x8 image head)
        -> TokenOQPFLoss           (token-masked L_seg + auxiliary terms)

Data layout is documented in `dataset/segmentation.py`::

    <data-root>/<split>/<sample_id>/
        {rgb.png, img_label.png, pt_label.png, label.png,
         points.npz, roi.npz, meta.json}

The legacy 224 path remains available with `--legacy`.

Examples
--------
Train with the default config (`configs/oqpf.yaml`)::

    python scripts/train.py

Use another config and override individual values on the CLI::

    python scripts/train.py --config configs/oqpf.yaml \
        --data-root datasets/waam --latent 64

The number of classes is *not* a training flag: it is derived from
``configs/classes.yaml`` (override the file with ``--classes``).  Add classes
there instead of editing the code.

Evaluate a checkpoint::

    python scripts/train.py --eval-only --resume checkpoints/oqpf/best.pt

Notes
-----
* Requires the M3DM environment: CUDA, ``pointnet2_ops``, ``knn_cuda``, DINO and
  Point-MAE checkpoints.
* ``--finetune-point-blocks 0`` keeps the point backbone fully frozen.
* The adapter computes ``r_P = [density, hole, plane residual]`` and
  ``s_P = w^T r_P`` from the native patch points. Only ``s_P`` is forwarded to
  the fusion block, where it is passed through to the losses; the fusion's
  forward computation uses the predicted ``s_hat``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "oqpf.yaml"


def load_config(path: Path) -> dict:
    import yaml

    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping, got {type(cfg).__name__}")
    return cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OQ-PF training / evaluation")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), type=str,
                   help="YAML config; CLI flags override its values")
    # data
    p.add_argument("--native", dest="native", action="store_true", default=True,
                   help="native-resolution 8x8 token pipeline (default)")
    p.add_argument("--legacy", dest="native", action="store_false",
                   help="use the old 224 resized pipeline")
    p.add_argument("--patch-size", default=8, type=int)
    p.add_argument("--roi-dilate", default=2, type=int)
    p.add_argument("--max-tokens", default=8192, type=int)
    p.add_argument("--max-points", default=32768, type=int)
    p.add_argument("--batch-size", default=1, type=int)
    p.add_argument("--roi-mode", default="per_instance",
                   choices=("per_instance", "union"),
                   help="one item per bead ROI, or one union ROI per frame")
    p.add_argument("--roi-class", default=1, type=int,
                   help="primary class id used as ROI instance seed")
    p.add_argument("--point-include-background", dest="point_include_background",
                   action="store_true", default=True,
                   help="include ROI class-0 points in point CE/Dice (default)")
    p.add_argument("--no-point-include-background", dest="point_include_background",
                   action="store_false",
                   help="train the point head on foreground points only")
    p.add_argument("--point-norm", default="axis", choices=("none", "unit", "axis"),
                   help="point cloud normalization before Point-MAE")
    p.add_argument("--pt-use-fused", dest="pt_use_fused",
                   action="store_true", default=True,
                   help="add gamma_pt * F_P to the point head (default)")
    p.add_argument("--no-pt-use-fused", dest="pt_use_fused",
                   action="store_false",
                   help="diagnostic: point head uses x_point + P_P only")
    p.add_argument("--pt-balance-ratio", default=1.0, type=float,
                   help="common:rare point sampling ratio; 0 disables")
    p.add_argument("--pt-rare-classes", nargs="+", type=int, default=[2],
                   help="rare classes used by point-level balanced sampling")
    p.add_argument("--local-radius", default=1, type=int,
                   help="fallback native token local context radius")
    p.add_argument("--local-radius-rgb", default=1, type=int,
                   help="RGB token local context radius; 0 disables")
    p.add_argument("--local-radius-point", default=2, type=int,
                   help="point token local context radius (2 -> 5x5)")
    p.add_argument("--quality-radius", default=1, type=int,
                   help="token neighbourhood used for r_P/s_P plane fitting")
    p.add_argument("--local-mode", default="conv", choices=("conv", "mean"))
    p.add_argument("--local-apply-rgb", dest="local_apply_rgb",
                   action="store_true", default=True)
    p.add_argument("--no-local-apply-rgb", dest="local_apply_rgb",
                   action="store_false")
    p.add_argument("--local-apply-point", dest="local_apply_point",
                   action="store_true", default=True)
    p.add_argument("--no-local-apply-point", dest="local_apply_point",
                   action="store_false")
    p.add_argument("--local-scale-init", default=0.1, type=float)
    p.add_argument("--data-root", default=None, type=str)
    p.add_argument("--train-split", default="train", type=str)
    p.add_argument("--val-split", default="val", type=str,
                   help="set to an empty string to skip validation")
    p.add_argument("--image-size", default=224, type=int)
    p.add_argument("--classes", default=str(CLASSES_PATH), type=str,
                   help="class definition YAML; num_classes is derived from it")
    p.add_argument("--num-workers", default=0, type=int)
    # backbones
    p.add_argument("--rgb-backbone", default="vit_base_patch8_224_dino", type=str)
    p.add_argument("--rgb-ckpt", default="", type=str,
                   help="manual RGB checkpoint (timm, .safetensors or official DINO)")
    p.add_argument("--rgb-pretrained", dest="rgb_pretrained",
                   action="store_true", default=True,
                   help="load timm pretrained RGB weights (default)")
    p.add_argument("--no-rgb-pretrained", dest="rgb_pretrained",
                   action="store_false",
                   help="randomly initialise the RGB backbone (offline / dry runs)")
    p.add_argument("--xyz-backbone", default="Point_MAE", type=str)
    p.add_argument("--point-ckpt", default="checkpoints/pointmae_pretrain.pth", type=str)
    p.add_argument("--point-pretrained", dest="point_pretrained",
                   action="store_true", default=True,
                   help="load the Point-MAE/Point-BERT checkpoint (default)")
    p.add_argument("--no-point-pretrained", dest="point_pretrained",
                   action="store_false",
                   help="randomly initialise the point backbone (train from scratch)")
    p.add_argument("--group-size", default=128, type=int)
    p.add_argument("--num-group", default=1024, type=int)
    p.add_argument("--finetune-point-blocks", default=2, type=int,
                   help="last N point-transformer blocks are trainable; 0 = frozen")
    p.add_argument("--finetune-point-stem", action="store_true",
                   help="also train the mini-PointNet encoder and positional embedding")
    # fusion
    p.add_argument("--grid", default=28, type=int,
                   help="patch grid; 28 matches the DINO ViT-B/8 token grid")
    p.add_argument("--d", default=256, type=int)
    p.add_argument("--latent", default=128, type=int)
    p.add_argument("--vae-hidden", default=128, type=int)
    p.add_argument("--pt-knn", default=8, type=int,
                   help="neighbours for the point kNN feature aggregation")
    p.add_argument("--use-gate", action="store_true",
                   help="enable the learned gPoE gate (paper ablation; default off)")
    # label filtering / patch grouping
    p.add_argument("--use-label-masks", dest="use_label_masks",
                   action="store_true", default=True,
                   help="only annotated patches (label>=1) enter attention / loss")
    p.add_argument("--no-label-masks", dest="use_label_masks",
                   action="store_false",
                   help="disable label filtering (debug / ablation)")
    p.add_argument("--ignore-background", dest="ignore_background",
                   action="store_true", default=True,
                   help="exclude label=0 from the segmentation losses")
    p.add_argument("--no-ignore-background", dest="ignore_background",
                   action="store_false")
    # inference-only plug-ins (unused while training)
    p.add_argument("--height-thresh-mm", default=1.5, type=float,
                   help="point-cloud bead height threshold for inference masks")
    p.add_argument("--sdk-lib-path", default="", type=str,
                   help="path to the VzNL RGB point-cloud SDK library (optional)")
    # optimisation
    p.add_argument("--epochs", default=100, type=int)
    p.add_argument("--lr", default=1e-3, type=float)
    p.add_argument("--point-lr", default=1e-5, type=float)
    p.add_argument("--weight-decay", default=0.01, type=float)
    p.add_argument("--grad-clip", default=1.0, type=float)
    # loss weights
    p.add_argument("--w-seg", default=1.0, type=float)
    p.add_argument("--w-cal", default=1.0, type=float,
                   help="weight of the shared-feature VAE reconstruction")
    p.add_argument("--w-kl", default=0.01, type=float)
    p.add_argument("--w-quality", default=1.0, type=float)
    p.add_argument("--w-priv", default=1e-3, type=float)
    p.add_argument("--w-align", default=0.02, type=float)
    p.add_argument("--img-class-weights", nargs="+", type=float, default=None,
                   help="CE/Dice class weights for the image head")
    p.add_argument("--pt-class-weights", nargs="+", type=float, default=None,
                   help="CE/Dice class weights for the point head")
    # runtime
    p.add_argument("--device", default="cuda", type=str)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--out-dir", default="checkpoints/oqpf", type=str)
    p.add_argument("--log-every", default=10, type=int)
    p.add_argument("--limit-batches", default=0, type=int,
                   help="stop each epoch after N batches (debug)")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume", default="", type=str)
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Load YAML defaults, then let CLI flags override them."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="")
    pre_args, _ = pre.parse_known_args(argv)

    explicit = bool(pre_args.config)
    path = Path(pre_args.config) if explicit else DEFAULT_CONFIG
    if explicit and not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    cfg = load_config(path) if path.exists() else {}

    p = build_parser()
    dests = {action.dest for action in p._actions}
    unknown = sorted(set(cfg) - dests - {"config"})
    if unknown:
        print(f"[warn] ignoring unknown config keys: {unknown}")

    p.set_defaults(**{
        key: value
        for key, value in cfg.items()
        if key in dests and key != "config"
    })
    p.set_defaults(config=str(path))

    args = p.parse_args(argv)
    if not args.data_root:
        p.error("--data-root is required (set it in the config or on the CLI)")
    # Class count is defined only by the class file -- no separate flag that
    # can drift out of sync with the label ids.
    args.num_classes = load_classes(args.classes).num_classes
    return args


def build_loaders(args: argparse.Namespace):
    from torch.utils.data import DataLoader

    from dataset.segmentation import build_dataset, collate_single

    train_set = build_dataset(
        args.data_root, args.train_split, args.image_size, require_label=True
    )
    train_loader = DataLoader(
        train_set,
        batch_size=1,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_single,
        pin_memory=False,
    )

    val_loader = None
    if args.val_split:
        try:
            val_set = build_dataset(
                args.data_root, args.val_split, args.image_size, require_label=True
            )
            val_loader = DataLoader(
                val_set,
                batch_size=1,
                shuffle=False,
                num_workers=args.num_workers,
                collate_fn=collate_single,
                pin_memory=False,
            )
        except FileNotFoundError:
            print(f"[warn] no '{args.val_split}' split under {args.data_root}; "
                  f"validation disabled")
    return train_loader, val_loader


def build_components(args: argparse.Namespace, device: torch.device):
    from oqpf.adapter import M3DMAdapter
    from oqpf.fusion import OQPFFusionBlock
    from oqpf.losses import OQPFLoss
    from oqpf.pfa import PatchFeatureExtractor

    extractor = PatchFeatureExtractor(
        device=device,
        rgb_backbone_name=args.rgb_backbone,
        rgb_ckpt_path=args.rgb_ckpt,
        rgb_pretrained=args.rgb_pretrained,
        xyz_backbone_name=args.xyz_backbone,
        group_size=args.group_size,
        num_group=args.num_group,
        point_ckpt_path=args.point_ckpt,
        point_pretrained=args.point_pretrained,
        finetune_point_blocks=args.finetune_point_blocks,
        finetune_point_stem=args.finetune_point_stem,
    ).to(device)
    if args.image_size % args.grid != 0:
        raise ValueError(
            f"image_size ({args.image_size}) must be divisible by grid ({args.grid})"
        )
    adapter = M3DMAdapter(
        extractor,
        image_size=args.image_size,
        grid=args.grid,
        stride=args.image_size // args.grid,
    )

    fusion = OQPFFusionBlock(
        num_classes=args.num_classes,
        d=args.d,
        latent=args.latent,
        vae_hidden=args.vae_hidden,
        pt_knn=args.pt_knn,
        use_gate=args.use_gate,
    ).to(device)

    criterion = OQPFLoss(
        w_seg=args.w_seg,
        w_cal=args.w_cal,
        w_kl=args.w_kl,
        w_quality=args.w_quality,
        w_priv=args.w_priv,
        w_align=args.w_align,
    )
    return extractor, adapter, fusion, criterion


def build_optimizer(extractor, fusion, args: argparse.Namespace):
    fusion_params = [p for p in fusion.parameters() if p.requires_grad]
    groups = [{"params": fusion_params, "lr": args.lr}]

    point_params = [
        p for p in extractor.backbone.xyz_backbone.parameters() if p.requires_grad
    ]
    if point_params:
        groups.append({"params": point_params, "lr": args.point_lr})

    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def move_to_device(batch: dict, device: torch.device) -> dict:
    out = {
        "rgb": batch["rgb"].to(device, non_blocking=True),
        "organized_pc": batch["organized_pc"].to(device, non_blocking=True),
        "label": batch["label"].to(device, non_blocking=True),
        "name": batch["name"],
    }
    for key in ("img_label", "pt_label"):
        if key in batch:
            out[key] = batch[key].to(device, non_blocking=True)
    return out


def run_forward(batch, extractor, adapter, fusion, device, args, sample: bool):
    """Shared forward used by train and eval.

    Returns ``(out, img_labels, pt_labels, valid_img, valid_pt, valid_patch)``.
    The valid masks are ``None`` when label filtering is disabled.
    """
    rgb = batch["rgb"]
    organized_pc = batch["organized_pc"]
    label = batch["label"]
    # Optional modality-specific annotations; fall back to the unified label.
    img_label = batch.get("img_label", label)
    pt_label = batch.get("pt_label", label)

    if args.use_label_masks:
        img_ann = (img_label >= 1).unsqueeze(0)      # [1,S,S]
        pt_ann = (pt_label >= 1).unsqueeze(0)        # [1,S,S]
    else:
        img_ann = None
        pt_ann = None

    patches = adapter(
        rgb.unsqueeze(0),
        organized_pc.unsqueeze(0),
        img_ann=img_ann,
        pt_ann=pt_ann,
        mode="train",
    )

    # Frozen extraction returns CPU tensors; fine-tuned extraction stays on GPU.
    rgb_patch = patches["rgb_patch"].to(device)
    pt_patch = patches["pt_patch"].to(device)
    point_patch_idx = patches["point_patch_idx"].to(device)
    flat_idx = patches["point_idx"].to(device)
    # Observed badness only; the fusion uses the predicted s_hat internally.
    s_P = patches["s_P"].to(device)
    point_feat = patches["point_feat"].to(device)
    point_grid = patches["point_grid"].to(device)
    point_xyz = patches["point_xyz"].to(device)

    patch_valid = patches["union_patch"].to(device) if args.use_label_masks else None
    point_valid = patches["point_valid"].to(device) if args.use_label_masks else None

    out = fusion(
        rgb_patch,
        pt_patch,
        point_patch_idx,
        h4=args.grid,
        w4=args.grid,
        img_size=args.image_size,
        quality=s_P,
        point_feat=point_feat,
        point_grid=point_grid,
        point_xyz=point_xyz,
        sample=sample,
        patch_valid=patch_valid,
        point_valid=point_valid,
    )

    img_labels = img_label.unsqueeze(0)                  # [1,S,S]
    pt_labels = pt_label.reshape(-1)[flat_idx].unsqueeze(0)  # [1,N]

    if args.use_label_masks and args.ignore_background:
        valid_img = patches["img_mask_224"].to(device)   # [1,1,S,S]
        valid_pt = point_valid                           # [1,N]
    else:
        valid_img = None
        valid_pt = None
    valid_patch = patch_valid

    return out, img_labels, pt_labels, valid_img, valid_pt, valid_patch


def check_labels(label: torch.Tensor, num_classes: int, name: str) -> None:
    lo = int(label.min())
    hi = int(label.max())
    if lo < 0 or hi >= num_classes:
        raise ValueError(
            f"sample '{name}' has label range [{lo},{hi}], "
            f"expected [0,{num_classes - 1}]; add the class to "
            f"configs/classes.yaml (or pass --classes)"
        )


def confusion(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    pred = pred.reshape(-1).long()
    target = target.reshape(-1).long()
    keep = (target >= 0) & (target < num_classes)
    if valid is not None:
        keep = keep & valid.reshape(-1).bool()
    if not bool(keep.any()):
        return torch.zeros(num_classes, num_classes, dtype=torch.float64)
    flat = target[keep] * num_classes + pred[keep]
    cm = torch.bincount(flat, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes).double()


def miou_f1(cm: torch.Tensor) -> tuple[float, float]:
    cm = cm.double()
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    # Average over classes that actually occur in the ground truth.  A class
    # with no samples (e.g. class 4 today) must not enter mIoU just because the
    # model happened to predict it somewhere.
    present = cm.sum(1) > 0
    iou = tp / (tp + fp + fn).clamp_min(1.0)
    f1 = 2.0 * tp / (2.0 * tp + fp + fn).clamp_min(1.0)
    if not bool(present.any()):
        return 0.0, 0.0
    return float(iou[present].mean()), float(f1[present].mean())


def train_one_epoch(
    loader, extractor, adapter, fusion, criterion, optimizer, device, args, epoch
):
    extractor.train()
    fusion.train()

    running = defaultdict(float)
    steps = 0
    start = time.time()

    for step, raw_batch in enumerate(loader):
        if args.limit_batches and step >= args.limit_batches:
            break
        batch = move_to_device(raw_batch, device)
        check_labels(batch["label"], args.num_classes, batch["name"])
        for key in ("img_label", "pt_label"):
            if key in batch:
                check_labels(batch[key], args.num_classes, f"{batch['name']}:{key}")

        out, img_labels, pt_labels, valid_img, valid_pt, valid_patch = run_forward(
            batch, extractor, adapter, fusion, device, args, sample=True
        )
        losses = criterion(
            out, img_labels, pt_labels,
            valid_img=valid_img, valid_pt=valid_pt, valid_patch=valid_patch,
        )

        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]],
                args.grad_clip,
            )
        optimizer.step()

        for key, value in losses.items():
            running[key] += float(value.detach())
        steps += 1

        if args.log_every and step % args.log_every == 0:
            msg = " ".join(f"{k}={v / steps:.4f}" for k, v in running.items())
            print(f"[epoch {epoch:03d} step {step:04d}] {msg}")

    elapsed = time.time() - start
    avg = {k: v / max(steps, 1) for k, v in running.items()}
    avg["seconds"] = elapsed
    return avg


@torch.no_grad()
def evaluate(loader, extractor, adapter, fusion, criterion, device, args):
    extractor.eval()
    fusion.eval()

    n_cls = args.num_classes
    cm_img = torch.zeros(n_cls, n_cls, dtype=torch.float64)
    cm_pt = torch.zeros(n_cls, n_cls, dtype=torch.float64)
    running = defaultdict(float)
    steps = 0

    for step, raw_batch in enumerate(loader):
        if args.limit_batches and step >= args.limit_batches:
            break
        batch = move_to_device(raw_batch, device)
        check_labels(batch["label"], args.num_classes, batch["name"])
        for key in ("img_label", "pt_label"):
            if key in batch:
                check_labels(batch[key], args.num_classes, f"{batch['name']}:{key}")

        out, img_labels, pt_labels, valid_img, valid_pt, valid_patch = run_forward(
            batch, extractor, adapter, fusion, device, args, sample=False
        )
        losses = criterion(
            out, img_labels, pt_labels,
            valid_img=valid_img, valid_pt=valid_pt, valid_patch=valid_patch,
        )
        for key, value in losses.items():
            running[key] += float(value.detach())
        steps += 1

        img_pred = out["img_logits"].argmax(1)[0]      # [S,S]
        pt_pred = out["pt_logits"].argmax(-1)[0]       # [N]
        img_valid = valid_img[0, 0] if valid_img is not None else None
        pt_valid = valid_pt[0] if valid_pt is not None else None
        cm_img += confusion(img_pred, img_labels[0], n_cls, valid=img_valid).cpu()
        cm_pt += confusion(pt_pred, pt_labels[0], n_cls, valid=pt_valid).cpu()

    miou_i, f1_i = miou_f1(cm_img)
    miou_p, f1_p = miou_f1(cm_pt)
    avg = {k: v / max(steps, 1) for k, v in running.items()}
    avg.update(
        {
            "img_miou": miou_i,
            "img_f1": f1_i,
            "pt_miou": miou_p,
            "pt_f1": f1_p,
            "mean_miou": 0.5 * (miou_i + miou_p),
        }
    )
    return avg


def save_checkpoint(
    path: Path, extractor, fusion, optimizer, epoch, best, args
):
    ckpt = {
        "epoch": epoch,
        "best_mean_miou": best,
        "fusion": fusion.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
    }
    if extractor.finetune_point_blocks > 0:
        ckpt["point_backbone"] = extractor.backbone.xyz_backbone.state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(path))


def load_checkpoint(path: str, extractor, fusion, optimizer=None):
    ckpt = torch.load(path, map_location="cpu")
    fusion.load_state_dict(ckpt["fusion"])
    if "point_backbone" in ckpt:
        missing, unexpected = extractor.backbone.xyz_backbone.load_state_dict(
            ckpt["point_backbone"], strict=False
        )
        if missing or unexpected:
            print(f"[resume] point backbone: missing={len(missing)} "
                  f"unexpected={len(unexpected)}")
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def build_native_loaders(args):
    from torch.utils.data import DataLoader

    from dataset.segmentation import build_native_dataset, collate_native

    train_set = build_native_dataset(
        args.data_root,
        args.train_split,
        patch_size=args.patch_size,
        roi_dilate=args.roi_dilate,
        max_tokens=args.max_tokens,
        max_points=args.max_points,
        require_label=True,
        seed=args.seed,
        roi_mode=args.roi_mode,
        roi_class=args.roi_class,
        point_include_background=args.point_include_background,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_native,
        pin_memory=False,
    )

    meta = train_set._read_meta(train_set.samples[0])
    val_loader = None
    if args.val_split:
        try:
            val_set = build_native_dataset(
                args.data_root,
                args.val_split,
                patch_size=args.patch_size,
                roi_dilate=args.roi_dilate,
                max_tokens=args.max_tokens,
                max_points=args.max_points,
                require_label=True,
                seed=args.seed + 1,
                roi_mode=args.roi_mode,
                roi_class=args.roi_class,
                point_include_background=args.point_include_background,
            )
            val_loader = DataLoader(
                val_set,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                collate_fn=collate_native,
                pin_memory=False,
            )
        except FileNotFoundError:
            print(f"[warn] no '{args.val_split}' split; validation disabled")
    return train_loader, val_loader, meta


def build_components_native(args, device, meta):
    from oqpf.native_adapter import NativeAdapter
    from oqpf.native_fusion import TokenOQPFFusionBlock
    from oqpf.native_losses import TokenOQPFLoss
    from oqpf.pfa import PatchFeatureExtractor

    extractor = PatchFeatureExtractor(
        device=device,
        rgb_backbone_name=args.rgb_backbone,
        rgb_ckpt_path=args.rgb_ckpt,
        rgb_pretrained=args.rgb_pretrained,
        xyz_backbone_name=args.xyz_backbone,
        group_size=args.group_size,
        num_group=args.num_group,
        point_ckpt_path=args.point_ckpt,
        point_pretrained=args.point_pretrained,
        finetune_point_blocks=args.finetune_point_blocks,
        finetune_point_stem=args.finetune_point_stem,
    ).to(device)

    grid_size = tuple(int(v) for v in meta["grid"])
    native_hw = (int(meta["height"]), int(meta["width"]))
    adapter = NativeAdapter(
        extractor,
        patch_size=args.patch_size,
        grid_size=grid_size,
        native_hw=native_hw,
        quality_radius=args.quality_radius,
        point_norm=args.point_norm,
    )
    fusion = TokenOQPFFusionBlock(
        num_classes=args.num_classes,
        d=args.d,
        latent=args.latent,
        vae_hidden=args.vae_hidden,
        pt_knn=args.pt_knn,
        use_gate=args.use_gate,
        patch_size=args.patch_size,
        local_radius=args.local_radius,
        local_radius_rgb=args.local_radius_rgb,
        local_radius_point=args.local_radius_point,
        local_mode=args.local_mode,
        local_apply_rgb=args.local_apply_rgb,
        local_apply_point=args.local_apply_point,
        local_scale_init=args.local_scale_init,
        pt_use_fused=args.pt_use_fused,
    ).to(device)
    criterion = TokenOQPFLoss(
        w_seg=args.w_seg,
        w_cal=args.w_cal,
        w_kl=args.w_kl,
        w_quality=args.w_quality,
        w_priv=args.w_priv,
        w_align=args.w_align,
        img_class_weights=args.img_class_weights,
        pt_class_weights=args.pt_class_weights,
        pt_balance_ratio=args.pt_balance_ratio,
        pt_rare_classes=args.pt_rare_classes,
    )
    return extractor, adapter, fusion, criterion


def move_native(batch: dict, device: torch.device) -> dict:
    out = {}
    for key in (
        "rgb_patches", "patch_coords", "img_patch_labels", "token_mask",
        "img_token_valid", "pt_token_valid", "points_per_pixel",
        "roi_label", "roi_box",
    ):
        out[key] = batch[key].to(device, non_blocking=True)
    for key in ("points", "point_uv", "point_token", "point_labels", "point_valid"):
        out[key] = [x.to(device, non_blocking=True) for x in batch[key]]
    for key in ("frames", "roi_ids", "heights", "widths", "names"):
        out[key] = batch[key]
    return out


def run_forward_native(
    batch, extractor, adapter, fusion, device, args, sample: bool
):
    patches = adapter(
        batch["rgb_patches"],
        batch["patch_coords"],
        batch["token_mask"],
        batch["points"],
        batch["point_uv"],
        batch["point_token"],
        batch["point_labels"],
        batch["point_valid"],
        img_token_valid=batch["img_token_valid"],
        pt_token_valid=batch["pt_token_valid"],
        points_per_pixel=batch["points_per_pixel"],
    )
    out = fusion(
        patches["rgb_tokens"],
        patches["pt_tokens"],
        patches["patch_coords"],
        patches["token_mask"],
        patches["token_has_point"],
        patches["grid_size"],
        quality=patches["s_P"],
        point_feat=patches["point_feat"],
        point_xyz=patches["point_xyz"],
        point_token=patches["point_token"],
        point_valid=patches["point_valid"],
        sample=sample,
    )
    return out, patches


def _check_native_labels(batch, num_classes: int) -> None:
    for name, labels in zip(batch["names"], batch["point_labels"]):
        if labels.numel():
            lo, hi = int(labels.min()), int(labels.max())
            if lo < 0 or hi >= num_classes:
                raise ValueError(
                    f"sample '{name}' point labels [{lo},{hi}] outside "
                    f"[0,{num_classes - 1}]"
                )
    img = batch["img_patch_labels"]
    if int(img.max()) >= num_classes:
        raise ValueError(
            f"image labels max {int(img.max())} outside [0,{num_classes - 1}]"
        )


def train_native_epoch(
    loader, extractor, adapter, fusion, criterion, optimizer, device, args, epoch
):
    extractor.train()
    fusion.train()
    running = defaultdict(float)
    steps = 0
    start = time.time()

    for step, raw_batch in enumerate(loader):
        if args.limit_batches and step >= args.limit_batches:
            break
        batch = move_native(raw_batch, device)
        _check_native_labels(batch, args.num_classes)
        out, patches = run_forward_native(
            batch, extractor, adapter, fusion, device, args, sample=True
        )
        losses = criterion(
            out,
            batch["img_patch_labels"],
            batch["point_labels"],
            batch["token_mask"],
            img_token_valid=batch["img_token_valid"],
            point_valid=batch["point_valid"],
            has_point_ctx=out["has_point_ctx"],
            roi_labels=batch["roi_label"],
            roi_boxes=batch["roi_box"],
        )
        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g["params"]],
                args.grad_clip,
            )
        optimizer.step()

        for key, value in losses.items():
            running[key] += float(value.detach())
        steps += 1
        if args.log_every and step % args.log_every == 0:
            msg = " ".join(f"{k}={v / steps:.4f}" for k, v in running.items())
            print(f"[epoch {epoch:03d} step {step:04d}] {msg}")

    avg = {k: v / max(steps, 1) for k, v in running.items()}
    avg["seconds"] = time.time() - start
    return avg


@torch.no_grad()
def evaluate_native(
    loader, extractor, adapter, fusion, criterion, device, args
):
    extractor.eval()
    fusion.eval()
    n_cls = args.num_classes

    roi_img, roi_pt = [], []
    cm_pt_frame = torch.zeros(n_cls, n_cls, dtype=torch.float64)
    canvases: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    running = defaultdict(float)
    steps = 0

    for step, raw_batch in enumerate(loader):
        if args.limit_batches and step >= args.limit_batches:
            break
        batch = move_native(raw_batch, device)
        _check_native_labels(batch, args.num_classes)
        out, _ = run_forward_native(
            batch, extractor, adapter, fusion, device, args, sample=False
        )
        losses = criterion(
            out,
            batch["img_patch_labels"],
            batch["point_labels"],
            batch["token_mask"],
            img_token_valid=batch["img_token_valid"],
            point_valid=batch["point_valid"],
            has_point_ctx=out["has_point_ctx"],
            roi_labels=batch["roi_label"],
            roi_boxes=batch["roi_box"],
        )
        for key, value in losses.items():
            running[key] += float(value.detach())
        steps += 1

        pred = out["img_logits"].argmax(1)            # [B,Hpix,Wpix]
        pred_np = pred.cpu().numpy()
        targets_np = batch["roi_label"].cpu().numpy()
        boxes_np = batch["roi_box"].cpu().numpy()
        p = int(getattr(args, "patch_size", 8))

        for b in range(pred.shape[0]):
            frame = batch["frames"][b]
            h, w = int(batch["heights"][b]), int(batch["widths"][b])
            y0, x0, bh, bw = [int(v) for v in boxes_np[b]]
            rh, rw = bh * p, bw * p
            pred_crop = pred_np[b, :rh, :rw]
            target_crop = targets_np[b, :rh, :rw]
            valid = target_crop != 255
            if bool(valid.any()):
                cm = confusion(
                    torch.from_numpy(pred_crop),
                    torch.from_numpy(target_crop), n_cls,
                    valid=torch.from_numpy(valid),
                )
                miou, _ = miou_f1(cm)
                roi_img.append(miou)

            if frame not in canvases:
                canvases[frame] = (
                    np.zeros((h, w), dtype=np.uint8),
                    np.zeros((h, w), dtype=np.uint8),
                )
            pc, gc = canvases[frame]
            ys, xs = y0 * p, x0 * p
            pc_crop = pc[ys:ys + rh, xs:xs + rw]
            gc_crop = gc[ys:ys + rh, xs:xs + rw]
            pc_crop[valid] = pred_crop[valid]
            gc_crop[valid] = target_crop[valid]

        for b, (logits, target, mask) in enumerate(zip(
            out["pt_logits"], batch["point_labels"], batch["point_valid"]
        )):
            if logits.shape[1] == 0:
                continue
            p = logits[0].argmax(-1)
            cm = confusion(p, target, n_cls, valid=mask)
            if bool(mask.any()):
                miou, _ = miou_f1(cm)
                roi_pt.append(miou)
            cm_pt_frame += cm.cpu()

    cm_img_frame = torch.zeros(n_cls, n_cls, dtype=torch.float64)
    for pc, gc in canvases.values():
        cm_img_frame += confusion(
            torch.from_numpy(pc), torch.from_numpy(gc), n_cls
        )
    frame_i, frame_i_f1 = miou_f1(cm_img_frame)
    frame_p, frame_p_f1 = miou_f1(cm_pt_frame)
    roi_i = float(np.mean(roi_img)) if roi_img else 0.0
    roi_p = float(np.mean(roi_pt)) if roi_pt else 0.0

    avg = {k: v / max(steps, 1) for k, v in running.items()}
    avg.update({
        # ROI-level (average over bead instances / valid points)
        "roi_img_miou": roi_i,
        "roi_pt_miou": roi_p,
        "roi_mean_miou": 0.5 * (roi_i + roi_p),
        # frame-level (stitched canvas + all points)
        "frame_img_miou": frame_i,
        "frame_img_f1": frame_i_f1,
        "frame_pt_miou": frame_p,
        "frame_pt_f1": frame_p_f1,
        "frame_mean_miou": 0.5 * (frame_i + frame_p),
        # aliases used by the training loop
        "img_miou": frame_i,
        "img_f1": frame_i_f1,
        "pt_miou": frame_p,
        "pt_f1": frame_p_f1,
        "mean_miou": 0.5 * (frame_i + frame_p),
    })
    return avg


def main_native(args) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    if args.eval_only and not args.resume:
        raise ValueError("--eval-only requires --resume")

    train_loader, val_loader, meta = build_native_loaders(args)
    extractor, adapter, fusion, criterion = build_components_native(
        args, device, meta
    )
    optimizer = build_optimizer(extractor, fusion, args)

    start_epoch = 0
    best = -1.0
    if args.resume:
        ckpt = load_checkpoint(args.resume, extractor, fusion, optimizer)
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best = float(ckpt.get("best_mean_miou", -1.0))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )

    if args.eval_only:
        if val_loader is None:
            raise RuntimeError("--eval-only needs a validation split")
        metrics = evaluate_native(
            val_loader, extractor, adapter, fusion, criterion, device, args
        )
        print("[eval] " + json.dumps(metrics, indent=2))
        return

    for epoch in range(start_epoch, args.epochs):
        train_metrics = train_native_epoch(
            train_loader, extractor, adapter, fusion, criterion, optimizer,
            device, args, epoch,
        )
        print(f"[epoch {epoch:03d}] train " + json.dumps(
            {k: round(v, 4) for k, v in train_metrics.items()}
        ))
        if val_loader is not None:
            val_metrics = evaluate_native(
                val_loader, extractor, adapter, fusion, criterion, device, args
            )
            print(f"[epoch {epoch:03d}] val " + json.dumps(
                {k: round(v, 4) for k, v in val_metrics.items()}
            ))
            score = val_metrics["mean_miou"]
            if score > best:
                best = score
                save_checkpoint(
                    out_dir / "best.pt", extractor, fusion, optimizer,
                    epoch, best, args,
                )
        save_checkpoint(
            out_dir / "last.pt", extractor, fusion, optimizer, epoch, best, args
        )


def main() -> None:
    args = parse_args()
    if getattr(args, "native", True):
        main_native(args)
        return

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    if args.eval_only and not args.resume:
        raise ValueError("--eval-only requires --resume")

    train_loader, val_loader = build_loaders(args)
    extractor, adapter, fusion, criterion = build_components(args, device)
    optimizer = build_optimizer(extractor, fusion, args)

    start_epoch = 0
    best = -1.0
    if args.resume:
        ckpt = load_checkpoint(args.resume, extractor, fusion, optimizer)
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best = float(ckpt.get("best_mean_miou", -1.0))
        print(f"[resume] {args.resume} epoch={start_epoch} best={best:.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    if args.eval_only:
        if val_loader is None:
            raise RuntimeError("--eval-only needs a validation split")
        metrics = evaluate(val_loader, extractor, adapter, fusion, criterion, device, args)
        print("[eval] " + json.dumps(metrics, indent=2))
        return

    for epoch in range(start_epoch, args.epochs):
        train_metrics = train_one_epoch(
            train_loader, extractor, adapter, fusion, criterion, optimizer,
            device, args, epoch,
        )
        print(f"[epoch {epoch:03d}] train " + json.dumps(
            {k: round(v, 4) for k, v in train_metrics.items()}
        ))

        if val_loader is not None:
            val_metrics = evaluate(
                val_loader, extractor, adapter, fusion, criterion, device, args
            )
            print(f"[epoch {epoch:03d}] val " + json.dumps(
                {k: round(v, 4) for k, v in val_metrics.items()}
            ))
            score = val_metrics["mean_miou"]
            if score > best:
                best = score
                save_checkpoint(out_dir / "best.pt", extractor, fusion, optimizer,
                                epoch, best, args)
                print(f"[epoch {epoch:03d}] saved best.pt (mean_miou={best:.4f})")

        save_checkpoint(out_dir / "last.pt", extractor, fusion, optimizer,
                        epoch, best, args)


if __name__ == "__main__":
    main()
