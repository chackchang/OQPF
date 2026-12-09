"""Smoke/full training for unsupervised masked cross-modal reconstruction.

Example smoke test (GTX 1650 4GB):
    python scripts/train_unsup.py \
        --data-root data/3D-AD --class-name rope \
        --epochs 1 --limit-batches 2 --max-points 8192 \
        --output-dir checkpoints/unsup_recon_rope --amp
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.mvtec3d_dataset import (
    MVTec3DUnsupDataset, collate_mvtec3d_unsup,
)
from oqpf.native_adapter import NativeAdapter
from oqpf.pfa import PatchFeatureExtractor
from oqpf.unsupervised_fusion import UnsupPureDualUNet
from oqpf.unsupervised_losses import UnsupervisedReconstructionLoss


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="data/3D-AD")
    p.add_argument("--class-name", default="rope")
    p.add_argument("--epochs", default=30, type=int)
    p.add_argument("--batch-size", default=1, type=int)
    p.add_argument("--accum-steps", default=8, type=int)
    p.add_argument("--lr", default=1e-4, type=float)
    p.add_argument("--weight-decay", default=0.01, type=float)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--native-hw", nargs=2, type=int, default=[0, 0],
                   help="0 0 = auto from dataset_stats.json (fallback 400x904)")
    p.add_argument("--patch-size", default=8, type=int)
    p.add_argument("--max-tokens", default=8192, type=int)
    p.add_argument("--max-points", default=32768, type=int)
    p.add_argument("--depth-scale", default=10.0, type=float)
    p.add_argument("--block-size", default=16, type=int)
    p.add_argument("--mask-ratio", default=0.45, type=float)
    p.add_argument("--mask-mode", default="asymmetric",
                   choices=("none", "symmetric", "asymmetric"))
    p.add_argument("--recon-mode", default="feature",
                   choices=("pixel", "feature", "both"))
    p.add_argument("--w-geo", default=1.0, type=float)
    p.add_argument("--w-tex", default=1.0, type=float)
    p.add_argument("--w-sem", default=0.1, type=float)
    p.add_argument("--w-quality", default=0.1, type=float)
    p.add_argument("--w-kl", default=0.0, type=float)
    p.add_argument("--remove-plane", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="override automatic plane-removal detection")
    p.add_argument("--limit-batches", default=0, type=int)
    p.add_argument("--limit-samples", default=0, type=int)
    p.add_argument("--output-dir", default="checkpoints/unsup_recon_rope")
    p.add_argument("--rgb-ckpt", default="checkpoints/dino_vitbase8_pretrain.pth")
    p.add_argument("--point-ckpt", default="checkpoints/pointmae_pretrain.pth")
    p.add_argument("--point-norm", default="pca_fixed",
                   choices=("none", "unit", "axis", "pca_fixed", "iso_fixed"))
    p.add_argument("--point-scale", nargs=3, type=float,
                   default=[50.0, 50.0, 5.0])
    return p


def move_batch(batch: dict, device: torch.device) -> dict:
    tensor_keys = (
        "rgb_patches", "clean_rgb_patches", "patch_coords", "token_mask",
        "img_token_valid", "pt_token_valid", "clean_img_token_valid",
        "clean_pt_token_valid", "block_token_mask", "points_per_pixel",
        "rgb_target", "depth_target", "depth_valid", "fg_mask",
        "block_mask", "gt_mask", "label",
    )
    for key in tensor_keys:
        batch[key] = batch[key].to(device)
    list_keys = (
        "points", "point_uv", "point_token", "point_labels", "point_valid",
        "clean_points", "clean_point_uv", "clean_point_token",
        "clean_point_labels", "clean_point_valid",
    )
    for key in list_keys:
        batch[key] = [x.to(device) for x in batch[key]]
    return batch


def adapter_forward(adapter, batch: dict, clean: bool) -> dict:
    pre = "clean_" if clean else ""
    return adapter(
        batch[f"{pre}rgb_patches"],
        batch["patch_coords"],
        batch["token_mask"],
        batch[f"{pre}points"],
        batch[f"{pre}point_uv"],
        batch[f"{pre}point_token"],
        batch[f"{pre}point_labels"],
        batch[f"{pre}point_valid"],
        img_token_valid=batch[f"{pre}img_token_valid"],
        pt_token_valid=batch[f"{pre}pt_token_valid"],
        points_per_pixel=batch["points_per_pixel"],
    )


def main() -> None:
    args = build_parser().parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable; using CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    H, W = int(args.native_hw[0]), int(args.native_hw[1])
    dataset = MVTec3DUnsupDataset(
        root=args.data_root, class_name=args.class_name, split="train",
        patch_size=args.patch_size, out_hw=(H, W),
        max_tokens=args.max_tokens, max_points=args.max_points,
        depth_scale=args.depth_scale, block_size=args.block_size,
        mask_ratio=args.mask_ratio, mask_mode=args.mask_mode,
        train_mask=True, seed=args.seed,
        limit_samples=args.limit_samples, remove_plane=args.remove_plane,
    )
    H, W = dataset.out_hw
    gy, gx = H // args.patch_size, W // args.patch_size
    loader = DataLoader(
        dataset, batch_size=1, shuffle=True, num_workers=0,
        collate_fn=collate_mvtec3d_unsup, pin_memory=False,
    )
    print(f"[data] {len(dataset)} train samples; grid={gy}x{gx}")

    extractor = PatchFeatureExtractor(
        device=device,
        rgb_ckpt_path=args.rgb_ckpt,
        point_ckpt_path=args.point_ckpt,
        finetune_point_blocks=0,
        finetune_point_stem=False,
    )
    adapter = NativeAdapter(
        extractor, patch_size=args.patch_size, grid_size=(gy, gx),
        native_hw=(H, W), quality_radius=1, point_norm=args.point_norm,
        point_scale=args.point_scale,
    ).to(device)
    extractor.eval()
    adapter.eval()
    for p in extractor.parameters():
        p.requires_grad = False
    for p in adapter.parameters():
        p.requires_grad = False

    model = UnsupPureDualUNet(
        patch_size=args.patch_size, style_dim=32,
        recon_mode=args.recon_mode,
    ).to(device)
    criterion = UnsupervisedReconstructionLoss(
        w_geo=args.w_geo, w_tex=args.w_tex, w_sem=args.w_sem,
        w_quality=args.w_quality, w_kl=args.w_kl,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=bool(args.amp and device.type == "cuda")
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )

    model.train()
    opt_step = 0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        start = time.time()
        running = {}
        n_batches = 0
        for step, raw in enumerate(loader):
            if args.limit_batches and step >= args.limit_batches:
                break
            n_batches += 1
            batch = move_batch(raw, device)
            with torch.no_grad():
                clean = adapter_forward(adapter, batch, clean=True)
                patches = adapter_forward(adapter, batch, clean=False)
            with torch.cuda.amp.autocast(
                enabled=bool(args.amp and device.type == "cuda")
            ):
                out = model(
                    patches["rgb_tokens"], patches["pt_tokens"],
                    patches["patch_coords"], patches["token_mask"],
                    patches["token_has_point"], patches["grid_size"],
                    pt_geom_tokens=patches["pt_geom_tokens"],
                    quality=patches["s_P"], r_p=patches["r_P"],
                    rgb_patches=patches["rgb_patches"], num_samples=1,
                    point_geom=patches["point_geom"],
                    point_uv=patches["point_uv"],
                    point_valid=patches["point_valid"],
                    clean_tokens=clean,
                    clean_rgb_patches=clean["rgb_patches"],
                    clean_point_geom=clean["point_geom"],
                    clean_point_uv=clean["point_uv"],
                    clean_point_valid=clean["point_valid"],
                )
                losses = criterion(
                    out, batch, recon_mode=args.recon_mode,
                )
                loss = losses["total"] / max(args.accum_steps, 1)
            scaler.scale(loss).backward()
            if (step + 1) % args.accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.detach())
            if step == 0 or (step + 1) % 5 == 0:
                msg = " ".join(
                    f"{k}={v / (step + 1):.4f}" for k, v in running.items()
                )
                print(f"[epoch {epoch:03d} step {step:04d}] {msg}", flush=True)

        if (step + 1) % args.accum_steps != 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        ckpt = {
            "model": model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "loss": {k: v / max(n_batches, 1) for k, v in running.items()},
            "seconds": time.time() - start,
        }
        torch.save(ckpt, out_dir / "last.pt")
        print(
            f"[epoch {epoch:03d}] "
            + " ".join(f"{k}={v / max(n_batches, 1):.4f}"
                       for k, v in running.items())
            + f" seconds={time.time() - start:.1f}",
            flush=True,
        )
    print(f"[done] wrote {out_dir / 'last.pt'}")


if __name__ == "__main__":
    main()