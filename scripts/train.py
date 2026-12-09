"""Training / evaluation for the pure dual-stream U-Net.

Per sample (batch size 1)::

    native rgb_patches [N,3,8,8] + points [N_pts,3]
        -> PatchFeatureExtractor   (frozen RGB + partially unfrozen point MAE)
        -> NativeAdapter           (DINO tokens, point tokens, r_P/s_P)
        -> PureDualUNet            (symmetric RGB/point encoders + style U-Net)
        -> PureDualUNetLoss        (seg + quality + style KL)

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
    p.add_argument("--point-norm", default="pca_fixed",
                   choices=("none", "unit", "axis", "pca_fixed", "iso_fixed"),
                   help="point cloud normalization before Point-MAE")
    p.add_argument("--point-scale", nargs=3, type=float,
                   default=[50.0, 50.0, 5.0],
                   help="fixed physical scale for pca_fixed/iso_fixed")
    p.add_argument("--quality-radius", default=1, type=int,
                   help="token neighbourhood used for r_P/s_P plane fitting")
    p.add_argument("--data-root", default=None, type=str)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="synchronized 2D/3D geometry + RGB photometric augment")
    p.add_argument("--oversample-class3", default=5, type=int,
                   help="repeat train RoIs containing class 3 N times (1=off)")
    p.add_argument("--oversample-class4", default=2, type=int,
                   help="repeat train RoIs containing class 4 N times (1=off)")
    p.add_argument("--train-split", default="train", type=str)
    p.add_argument("--val-split", default="val", type=str,
                   help="set to an empty string to skip validation")
    p.add_argument("--classes", default=str(CLASSES_PATH), type=str,
                   help="class definition YAML; num_classes is derived from it")
    p.add_argument("--num-workers", default=4, type=int)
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
    p.add_argument("--finetune-point-blocks", default=6, type=int,
                   help="last N point-transformer blocks are trainable; 0 = frozen")
    p.add_argument("--finetune-point-stem", action=argparse.BooleanOptionalAction, default=True,
                   help="also train the mini-PointNet encoder and positional embedding")
    # fusion
    p.add_argument("--use-style", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="enable the global boundary-style CVAE; --no-use-style "
                        "uses a zero latent and skips style KL")
    p.add_argument("--use-pt-feat", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="keep the Point-MAE pt_feat skip connection in the "
                        "point head; --no-use-pt-feat removes it")
    p.add_argument("--style-dim", default=32, type=int,
                   help="global boundary-style CVAE latent dimension")
    p.add_argument("--w-kl-style", default=0.005, type=float,
                   help="weight for posterior-to-prior style KL")
    p.add_argument("--style-kl-warmup", default=5, type=int,
                   help="linear warmup epochs for the style KL term")
    p.add_argument("--num-samples", default=4, type=int,
                   help="prior style samples per RoI during validation")
    # optimisation
    p.add_argument("--epochs", default=80, type=int)
    p.add_argument("--lr", default=2e-4, type=float)
    p.add_argument("--point-lr", default=5e-5, type=float)
    p.add_argument("--warmup-epochs", default=5, type=int,
                   help="linear LR warmup epochs")
    p.add_argument("--weight-decay", default=0.03, type=float)
    p.add_argument("--grad-clip", default=1.0, type=float)
    # loss weights
    p.add_argument("--w-seg", default=2.0, type=float)
    p.add_argument("--w-quality", default=2.0, type=float)
    p.add_argument("--pt-balance-ratio", default=0.0, type=float,
                   help="common:rare point sampling ratio; 0 disables")
    p.add_argument("--pt-rare-classes", nargs="+", type=int, default=[2],
                   help="rare classes used by point-level balanced sampling")
    p.add_argument("--img-class-weights", nargs="+", type=float, default=None,
                   help="CE/Dice class weights for the image head")
    p.add_argument("--pt-class-weights", nargs="+", type=float, default=None,
                   help="CE/Dice class weights for the point head")
    # runtime
    p.add_argument("--device", default="cuda", type=str)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--out-dir",
                   default="checkpoints/oqpf_putr_dual_generalize_fintun",
                   type=str)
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
    gate_params = [
        p for name, p in fusion.named_parameters()
        if p.requires_grad
        and (name == "gate_floors" or name.startswith("quality_convs."))
    ]
    gate_ids = {id(p) for p in gate_params}
    fusion_params = [
        p for p in fusion.parameters()
        if p.requires_grad and id(p) not in gate_ids
    ]
    groups = [{"params": fusion_params, "lr": args.lr, "name": "fusion"}]
    if gate_params:
        groups.append({
            "params": gate_params,
            "lr": 2.0 * args.lr,
            "name": "quality_gate",
        })

    adapter_params = [
        p for name, p in adapter.named_parameters()
        if not name.startswith("features.") and p.requires_grad
    ]
    if adapter_params:
        groups.append({
            "params": adapter_params, "lr": args.lr, "name": "adapter",
        })

    point_params = [
        p for p in extractor.backbone.xyz_backbone.parameters() if p.requires_grad
    ]
    if point_params:
        groups.append({
            "params": point_params, "lr": args.point_lr, "name": "point",
        })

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


def per_class_iou_recall(cm: torch.Tensor):
    cm = cm.double()
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    iou = tp / (tp + fp + fn).clamp_min(1.0)
    recall = tp / (tp + fn).clamp_min(1.0)
    return iou, recall, cm.sum(1)


def save_checkpoint(
    path: Path, extractor, adapter, fusion, optimizer, epoch, best_fg, args,
    best_defect: float | None = None,
):
    ckpt = {
        "epoch": epoch,
        "best_fg_miou": best_fg,
        "fusion": fusion.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
    }
    if best_defect is not None:
        ckpt["best_defect_miou"] = best_defect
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
    # Ignore archived keys that are not part of the current model.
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


def _worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker an independent augmentation RNG."""
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    dataset = info.dataset
    if hasattr(dataset, "_aug_rng"):
        base = int(getattr(dataset, "seed", 0))
        dataset._aug_rng = np.random.default_rng(
            base + 20261203 + int(worker_id)
        )


def build_native_loaders(args):
    from torch.utils.data import DataLoader

    from dataset.native_dataset import build_native_dataset, collate_native

    num_workers = int(getattr(args, "num_workers", 0))
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": _worker_init_fn if num_workers > 0 else None,
    }

    rare_oversample = {}
    if int(getattr(args, "oversample_class3", 1)) > 1:
        rare_oversample[3] = int(args.oversample_class3)
    if int(getattr(args, "oversample_class4", 1)) > 1:
        rare_oversample[4] = int(args.oversample_class4)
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
        rare_oversample=rare_oversample,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_native,
        **loader_kwargs,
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
                collate_fn=collate_native,
                **loader_kwargs,
            )
        except FileNotFoundError:
            print(f"[warn] no '{args.val_split}' split; validation disabled")
    return train_loader, val_loader, meta


def build_components_native(args, device, meta):
    from oqpf.native_adapter import NativeAdapter
    from oqpf.native_fusion import PureDualUNet
    from oqpf.native_losses import PureDualUNetLoss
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
        point_scale=getattr(args, "point_scale", [50.0, 50.0, 5.0]),
    ).to(device)
    fusion = PureDualUNet(
        num_classes=args.num_classes,
        patch_size=args.patch_size,
        style_dim=getattr(args, "style_dim", 32),
        use_style=bool(getattr(args, "use_style", True)),
        use_pt_feat=bool(getattr(args, "use_pt_feat", True)),
    ).to(device)
    criterion = PureDualUNetLoss(
        w_seg=args.w_seg,
        w_quality=args.w_quality,
        w_kl_style=getattr(args, "w_kl_style", 0.005),
        pt_balance_ratio=getattr(args, "pt_balance_ratio", 0.0),
        pt_rare_classes=getattr(args, "pt_rare_classes", [2]),
        img_class_weights=args.img_class_weights,
        pt_class_weights=args.pt_class_weights,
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
    batch, extractor, adapter, fusion, device, args,
    roi_labels: torch.Tensor | None = None,
    roi_boxes: torch.Tensor | None = None,
    img_labels: torch.Tensor | None = None,
    num_samples: int = 1,
    return_token_features: bool = False,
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
        return_token_features=return_token_features,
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
    adapter.train()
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
    adapter.eval()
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
            batch, extractor, adapter, fusion, device, args,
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

    img_iou, img_rec, img_sup = per_class_iou_recall(cm_img_frame)
    pt_iou, pt_rec, pt_sup = per_class_iou_recall(cm_pt_frame)

    def _iou_at(values, c):
        return float(values[c]) if c < len(values) else 0.0

    defect_miou = (
        0.35 * _iou_at(img_iou, 2) + 0.35 * _iou_at(pt_iou, 2)
        + 0.15 * _iou_at(img_iou, 4) + 0.15 * _iou_at(pt_iou, 4)
    )
    per_class = {}
    for c in range(n_cls):
        per_class[f"img_c{c}_iou"] = float(img_iou[c])
        per_class[f"img_c{c}_recall"] = float(img_rec[c])
        per_class[f"pt_c{c}_iou"] = float(pt_iou[c])
        per_class[f"pt_c{c}_recall"] = float(pt_rec[c])
        per_class[f"img_c{c}_support"] = float(img_sup[c])
        per_class[f"pt_c{c}_support"] = float(pt_sup[c])

    avg = {k: v / max(steps, 1) for k, v in running.items()}
    avg.update(per_class)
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
        # defect-weighted selection score: depression 70%, LOF 30%
        "defect_miou": defect_miou,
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
    warmup_epochs = int(getattr(args, "warmup_epochs", 0))
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(args.epochs) - warmup_epochs),
            eta_min=1e-6,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(args.epochs)), eta_min=1e-6
        )

    start_epoch = 0
    best_fg = -1.0
    best_defect = -1.0
    if args.resume:
        ckpt = load_checkpoint(
            args.resume, extractor, fusion, adapter,
            None if args.eval_only else optimizer,
        )
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_fg = float(ckpt.get("best_fg_miou", -1.0))
        best_defect = float(ckpt.get("best_defect_miou", -1.0))
        if not args.eval_only and start_epoch > 0:
            # The scheduler is rebuilt from scratch; fast-forward it so the
            # resumed epoch gets the same LR it would have had in one run.
            for _ in range(start_epoch):
                scheduler.step()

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
        train_metrics["lr"] = next(
            float(g["lr"]) for g in optimizer.param_groups
            if g.get("name") == "fusion"
        )
        train_metrics["gate_lr"] = next(
            (float(g["lr"]) for g in optimizer.param_groups
             if g.get("name") == "quality_gate"), float("nan")
        )
        train_metrics["point_lr"] = next(
            (float(g["lr"]) for g in optimizer.param_groups
             if g.get("name") == "point"), float("nan")
        )
        with torch.no_grad():
            floors = torch.sigmoid(fusion.gate_floors).cpu().tolist()
        for i, floor in enumerate(floors):
            train_metrics[f"gate_floor_{i}"] = float(floor)
        train_log = {
            k: (round(v, 6) if k in ("lr", "gate_lr", "point_lr")
                else round(v, 4))
            for k, v in train_metrics.items()
        }
        print(f"[epoch {epoch:03d}] train " + json.dumps(train_log))
        if val_loader is not None:
            val_metrics = evaluate_native(
                val_loader, extractor, adapter, fusion, criterion, device, args
            )
            print(f"[epoch {epoch:03d}] val " + json.dumps(
                {k: round(v, 4) for k, v in val_metrics.items()}
            ))
            score = val_metrics["defect_miou"]
            if val_metrics["fg_miou"] > best_fg:
                best_fg = val_metrics["fg_miou"]
            if score > best_defect:
                best_defect = score
                save_checkpoint(
                    out_dir / "best.pt", extractor, adapter, fusion, optimizer,
                    epoch, best_fg, args, best_defect=best_defect,
                )
                save_checkpoint(
                    out_dir / "best_defect.pt", extractor, adapter, fusion,
                    optimizer, epoch, best_fg, args,
                    best_defect=best_defect,
                )
                print(
                    f"[epoch {epoch:03d}] saved best.pt/best_defect.pt "
                    f"(defect_miou={best_defect:.4f}, fg_miou={best_fg:.4f})"
                )
        save_checkpoint(
            out_dir / "last.pt", extractor, adapter, fusion, optimizer, epoch,
            best_fg, args, best_defect=best_defect,
        )
        if epoch % 5 == 0:
            snap = out_dir / f"epoch_{epoch:03d}.pt"
            save_checkpoint(
                snap, extractor, adapter, fusion, optimizer, epoch,
                best_fg, args, best_defect=best_defect,
            )
            print(f"[epoch {epoch:03d}] saved snapshot {snap.name}")
        scheduler.step()


def main() -> None:
    main_native(parse_args())


if __name__ == "__main__":
    main()
