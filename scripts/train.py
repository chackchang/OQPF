"""Training / evaluation for the native 8x8 OQ-PF pipeline.

Per sample (batch size 1; the point branch is per-sample)::

    native rgb_patches [N,3,8,8] + points [N_pts,3]
        -> PatchFeatureExtractor   (frozen RGB + partially unfrozen point MAE)
        -> NativeAdapter           (DINO tokens, point-token aggregation, r_P/s_P)
        -> TokenOQPFFusionBlock    (gPoE per token, 8x8 image head)
        -> TokenOQPFLoss           (token-masked L_seg + auxiliary terms)

Data layout is documented in `dataset/native_dataset.py`::

    <data-root>/<split>/<sample_id>/
        {rgb.png, img_label.png, pt_label.png, label.png,
         points.npz, rois.npz, meta.json}

Examples
--------
Train with the default config (`configs/oqpf.yaml`)::

    python scripts/train.py

Evaluate a checkpoint::

    python scripts/train.py --eval-only --resume checkpoints/oqpf/best.pt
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
                   help="diagnostic: remove the gamma*LN(F_P) residual")
    p.add_argument("--pt-balance-ratio", default=1.0, type=float,
                   help="common:rare point sampling ratio; 0 disables")
    p.add_argument("--pt-rare-classes", nargs="+", type=int, default=[2],
                   help="rare classes used by point-level balanced sampling")
    p.add_argument("--local-radius", default=1, type=int,
                   help="fallback native token local context radius")
    p.add_argument("--local-radius-rgb", default=2, type=int,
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
    p.add_argument("--arch", default="pure_dual",
                   choices=("pure_dual", "style"),
                   help="fusion architecture")
    p.add_argument("--augment", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="synchronized 2D/3D geometry + RGB photometric augment")
    p.add_argument("--train-sample", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="use stochastic gPoE sampling during training only")
    p.add_argument("--train-split", default="train", type=str)
    p.add_argument("--val-split", default="val", type=str,
                   help="set to an empty string to skip validation")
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
    p.add_argument("--point-ckpt", default="checkpoints/pointmae_pretrain.pth",
                   type=str)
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
    p.add_argument("--d", default=256, type=int)
    p.add_argument("--latent", default=128, type=int)
    p.add_argument("--vae-hidden", default=128, type=int)
    p.add_argument("--style-dim", default=32, type=int,
                   help="global boundary-style CVAE latent dimension")
    p.add_argument("--w-kl-style", default=0.005, type=float,
                   help="weight for posterior-to-prior style KL")
    p.add_argument("--w-proto-sep", default=0.01, type=float,
                   help="weight for class-prototype separation")
    p.add_argument("--style-kl-warmup", default=5, type=int,
                   help="linear warmup epochs for the style KL term")
    p.add_argument("--num-samples", default=1, type=int,
                   help="prior style samples per RoI during validation")
    p.add_argument("--pt-knn", default=8, type=int,
                   help="neighbours for the point kNN feature aggregation")
    # optimisation
    p.add_argument("--epochs", default=100, type=int)
    p.add_argument("--lr", default=1e-3, type=float)
    p.add_argument("--point-lr", default=1e-5, type=float)
    p.add_argument("--weight-decay", default=0.01, type=float)
    p.add_argument("--grad-clip", default=1.0, type=float)
    # loss weights
    p.add_argument("--w-seg", default=1.0, type=float)
    p.add_argument("--w-seg-shared", default=1.0, type=float,
                   help="auxiliary seg loss on the shared decoder (train only)")
    p.add_argument("--w-cal", default=1.0, type=float,
                   help="weight of the shared-feature VAE reconstruction")
    p.add_argument("--w-kl", default=0.01, type=float)
    p.add_argument("--w-quality", default=1.0, type=float)
    p.add_argument("--w-priv", default=1e-3, type=float)
    p.add_argument("--w-align", default=0.002, type=float)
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


def build_optimizer(extractor, adapter, fusion, args: argparse.Namespace):
    fusion_params = [p for p in fusion.parameters() if p.requires_grad]
    groups = [{"params": fusion_params, "lr": args.lr}]

    adapter_params = [
        p for name, p in adapter.named_parameters()
        if not name.startswith("features.") and p.requires_grad
    ]
    if adapter_params:
        groups.append({"params": adapter_params, "lr": args.lr})

    point_params = [
        p for p in extractor.backbone.xyz_backbone.parameters() if p.requires_grad
    ]
    if point_params:
        groups.append({"params": point_params, "lr": args.point_lr})

    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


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


def miou_f1(
    cm: torch.Tensor, ignore_background: bool = False
) -> tuple[float, float]:
    cm = cm.double()
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    # Average over classes that actually occur in the ground truth.  A class
    # with no samples (e.g. class 4 today) must not enter mIoU just because the
    # model happened to predict it somewhere.
    present = cm.sum(1) > 0
    if ignore_background:
        present = present.clone()
        present[0] = False
    iou = tp / (tp + fp + fn).clamp_min(1.0)
    f1 = 2.0 * tp / (2.0 * tp + fp + fn).clamp_min(1.0)
    if not bool(present.any()):
        return 0.0, 0.0
    return float(iou[present].mean()), float(f1[present].mean())


def save_checkpoint(
    path: Path, extractor, adapter, fusion, optimizer, epoch, best_fg, args
):
    ckpt = {
        "epoch": epoch,
        "best_fg_miou": best_fg,
        "fusion": fusion.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
    }
    if extractor.finetune_point_blocks > 0:
        ckpt["point_backbone"] = extractor.backbone.xyz_backbone.state_dict()
    ckpt["adapter"] = {
        k: v for k, v in adapter.state_dict().items()
        if not k.startswith("features.")
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(path))


def load_checkpoint(
    path: str, extractor, fusion, adapter=None, optimizer=None
):
    ckpt = torch.load(path, map_location="cpu")
    # Older B checkpoints still carry the removed gPoE gate parameters.
    # Keep them out of the strict load and report what was ignored.
    state = ckpt["fusion"]
    model_keys = set(fusion.state_dict().keys())
    model_state = fusion.state_dict()
    filtered = {}
    shape_skipped = []
    for k, v in state.items():
        if k not in model_keys:
            continue
        if tuple(v.shape) != tuple(model_state[k].shape):
            shape_skipped.append(k)
            continue
        filtered[k] = v
    dropped = sorted(set(state) - model_keys)
    missing, unexpected = fusion.load_state_dict(filtered, strict=False)
    if dropped:
        print(f"[resume] fusion: ignored {len(dropped)} removed-branch keys "
              f"({', '.join(dropped[:4])}{'...' if len(dropped) > 4 else ''})")
    if shape_skipped:
        print(f"[resume] fusion: skipped {len(shape_skipped)} shape-mismatched "
              f"keys ({', '.join(shape_skipped[:4])}"
              f"{'...' if len(shape_skipped) > 4 else ''})")
    if missing or unexpected:
        print(f"[resume] fusion: missing={len(missing)} "
              f"unexpected={len(unexpected)}")
    if "point_backbone" in ckpt:
        missing, unexpected = extractor.backbone.xyz_backbone.load_state_dict(
            ckpt["point_backbone"], strict=False
        )
        if missing or unexpected:
            print(f"[resume] point backbone: missing={len(missing)} "
                  f"unexpected={len(unexpected)}")
    if adapter is not None and "adapter" in ckpt:
        adapter.load_state_dict(ckpt["adapter"], strict=False)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def build_native_loaders(args):
    from torch.utils.data import DataLoader

    from dataset.native_dataset import build_native_dataset, collate_native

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
        augment=bool(args.augment),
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
    from oqpf.native_losses import PureDualUNetLoss, TokenOQPFLoss
    from oqpf.pfa import PatchFeatureExtractor

    arch = str(getattr(args, "arch", "pure_dual"))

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
    ).to(device)
    if arch == "pure_dual":
        from oqpf.pure_dual import PureDualUNetFusionBlock

        fusion = PureDualUNetFusionBlock(
            num_classes=args.num_classes,
            patch_size=args.patch_size,
            style_dim=getattr(args, "style_dim", 32),
        ).to(device)
        criterion = PureDualUNetLoss(
            w_seg=args.w_seg,
            w_quality=args.w_quality,
            w_kl_style=getattr(args, "w_kl_style", 0.005),
            img_class_weights=args.img_class_weights,
            pt_class_weights=args.pt_class_weights,
        )
    else:
        fusion = TokenOQPFFusionBlock(
            num_classes=args.num_classes,
            d=args.d,
            latent=args.latent,
            vae_hidden=args.vae_hidden,
            pt_knn=args.pt_knn,
            patch_size=args.patch_size,
            local_radius=args.local_radius,
            local_radius_rgb=args.local_radius_rgb,
            local_radius_point=args.local_radius_point,
            local_mode=args.local_mode,
            local_apply_rgb=args.local_apply_rgb,
            local_apply_point=args.local_apply_point,
            local_scale_init=args.local_scale_init,
            pt_use_fused=args.pt_use_fused,
            style_dim=getattr(args, "style_dim", 32),
        ).to(device)
        criterion = TokenOQPFLoss(
            w_seg=args.w_seg,
            w_seg_shared=getattr(args, "w_seg_shared", 0.0),
            w_cal=args.w_cal,
            w_kl=args.w_kl,
            w_quality=args.w_quality,
            w_priv=args.w_priv,
            w_align=args.w_align,
            w_kl_style=getattr(args, "w_kl_style", 0.005),
            w_proto_sep=getattr(args, "w_proto_sep", 0.01),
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
    batch, extractor, adapter, fusion, device, args, sample: bool,
    roi_labels: torch.Tensor | None = None,
    roi_boxes: torch.Tensor | None = None,
    img_labels: torch.Tensor | None = None,
    num_samples: int = 1,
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
        pt_geom_tokens=patches["pt_geom_tokens"],
        quality=patches["s_P"],
        r_p=patches["r_P"],
        rgb_patches=patches["rgb_patches"],
        roi_labels=roi_labels,
        img_labels=img_labels,
        roi_boxes=roi_boxes,
        num_samples=num_samples,
        point_feat=patches["point_feat"],
        point_xyz=patches["point_xyz"],
        point_geom=patches["point_geom"],
        point_uv=patches["point_uv"],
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
    warmup = int(getattr(args, "style_kl_warmup", 0))
    style_scale = (
        min(1.0, float(epoch + 1) / max(warmup, 1)) if warmup > 0 else 1.0
    )

    for step, raw_batch in enumerate(loader):
        if args.limit_batches and step >= args.limit_batches:
            break
        batch = move_native(raw_batch, device)
        _check_native_labels(batch, args.num_classes)
        out, patches = run_forward_native(
            batch, extractor, adapter, fusion, device, args,
            sample=bool(getattr(args, "train_sample", False)),
            roi_labels=batch["roi_label"],
            img_labels=batch["img_patch_labels"],
            roi_boxes=batch["roi_box"],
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
            style_kl_scale=style_scale,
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
        for key in ("priv_gate_I", "priv_norm_I"):
            running[key] += float(out[key])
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
            batch, extractor, adapter, fusion, device, args, sample=False,
            num_samples=int(getattr(args, "num_samples", 1)),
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
        for key in ("priv_gate_I", "priv_norm_I"):
            running[key] += float(out[key])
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
    # Model selection uses foreground-only mIoU: background dominates the
    # pixel/point counts and otherwise chooses an early background-heavy epoch.
    frame_i_fg, frame_i_fg_f1 = miou_f1(
        cm_img_frame, ignore_background=True
    )
    frame_p_fg, frame_p_fg_f1 = miou_f1(
        cm_pt_frame, ignore_background=True
    )
    roi_i = float(np.mean(roi_img)) if roi_img else 0.0
    roi_p = float(np.mean(roi_pt)) if roi_pt else 0.0
    fg_miou = 0.5 * (frame_i_fg + frame_p_fg)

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
        # foreground-only frame metrics (classes 1..4; class 0 excluded)
        "frame_img_fg_miou": frame_i_fg,
        "frame_img_fg_f1": frame_i_fg_f1,
        "frame_pt_fg_miou": frame_p_fg,
        "frame_pt_fg_f1": frame_p_fg_f1,
        "fg_img_miou": frame_i_fg,
        "fg_pt_miou": frame_p_fg,
        "fg_miou": fg_miou,
        # aliases used by the training loop / logging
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
    optimizer = build_optimizer(extractor, adapter, fusion, args)

    start_epoch = 0
    best_fg = -1.0
    if args.resume:
        ckpt = load_checkpoint(
            args.resume, extractor, fusion, adapter, optimizer
        )
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_fg = float(ckpt.get("best_fg_miou", -1.0))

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
            score = val_metrics["fg_miou"]
            if score > best_fg:
                best_fg = score
                save_checkpoint(
                    out_dir / "best.pt", extractor, adapter, fusion, optimizer,
                    epoch, best_fg, args,
                )
                print(
                    f"[epoch {epoch:03d}] saved best.pt "
                    f"(fg_miou={best_fg:.4f})"
                )
        save_checkpoint(
            out_dir / "last.pt", extractor, adapter, fusion, optimizer, epoch,
            best_fg, args,
        )


def main() -> None:
    main_native(parse_args())


if __name__ == "__main__":
    main()
