"""Evaluate the unsupervised reconstruction model on MVTec 3D-AD / Eyecandies.

Feature mode uses:

    e_geo = |geom_rec - clean_point_geometry|
    e_tex = |tex_rec  - clean_texture_feature|
    e_sem = 1 - cosine(sem_rec, clean_semantic_feature)
    anom  = w1 * norm(e_geo) + norm(e_tex) + norm(e_sem)

Normalization statistics are collected from a normal calibration split
(default ``val``).  Reports I-AUROC, P-AUROC, AUPRO@0.3, AUPRO@1% and PRO@1%.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset.mvtec3d_dataset import (
    MVTec3DUnsupDataset, collate_mvtec3d_unsup, RGB_MEAN, RGB_STD,
)
from oqpf.native_adapter import NativeAdapter
from oqpf.pfa import PatchFeatureExtractor
from oqpf.unsupervised_fusion import UnsupPureDualUNet
from train_unsup import adapter_forward, move_batch
from utils.unsup_au_pro import calculate_au_pro


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="data/3D-AD")
    p.add_argument("--class-name", default="rope")
    p.add_argument("--split", default="test")
    p.add_argument("--native-hw", nargs=2, type=int, default=[0, 0],
                   help="0 0 = auto from dataset_stats.json (fallback 400x904)")
    p.add_argument("--patch-size", default=8, type=int)
    p.add_argument("--max-tokens", default=8192, type=int)
    p.add_argument("--max-points", default=32768, type=int)
    p.add_argument("--recon-mode", default="feature",
                   choices=("pixel", "feature", "both"))
    p.add_argument("--calib-split", default="val")
    p.add_argument("--calib-samples", default=16, type=int)
    p.add_argument("--calib-json", default="")
    p.add_argument("--limit-samples", default=0, type=int,
                   help="smoke: balanced subset across test defect types")
    p.add_argument("--num-samples", default=1, type=int,
                   help="kept for CLI compatibility; deterministic style uses k=1")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--remove-plane", action=argparse.BooleanOptionalAction,
                   default=None)
    p.add_argument("--out-dir", default="reports/unsup_recon/rope")
    p.add_argument("--rgb-ckpt", default="checkpoints/dino_vitbase8_pretrain.pth")
    p.add_argument("--point-ckpt", default="checkpoints/pointmae_pretrain.pth")
    p.add_argument("--point-norm", default="pca_fixed",
                   choices=("none", "unit", "axis", "pca_fixed", "iso_fixed"))
    p.add_argument("--point-scale", nargs=3, type=float,
                   default=[50.0, 50.0, 5.0])
    return p


def balanced_subset(dataset, limit: int):
    if limit <= 0:
        return dataset
    buckets = defaultdict(list)
    for item in dataset.items:
        buckets[item[4]].append(item)
    per = max(1, int(np.ceil(limit / max(len(buckets), 1))))
    selected = []
    for key in sorted(buckets):
        selected.extend(buckets[key][:per])
    dataset.items = selected[:limit]
    return dataset


def denorm_rgb(x: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(RGB_MEAN, device=x.device).view(3, 1, 1)
    std = torch.tensor(RGB_STD, device=x.device).view(3, 1, 1)
    y = (x * std + mean).clamp(0, 1)
    return (y.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def save_diagnostic(path: Path, rgb: np.ndarray, gt: np.ndarray,
                    w1: np.ndarray, anom: np.ndarray, title: str):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), dpi=300)
    axes[0].imshow(rgb); axes[0].set_title("原图", fontsize=12)
    axes[1].imshow(gt, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("真实掩码", fontsize=12)
    im1 = axes[2].imshow(w1, cmap="viridis")
    axes[2].set_title("质量门控 w1", fontsize=12)
    fig.colorbar(im1, ax=axes[2], fraction=0.035, pad=0.02)
    im2 = axes[3].imshow(anom, cmap="turbo")
    axes[3].set_title("最终异常热力图", fontsize=12)
    fig.colorbar(im2, ax=axes[3], fraction=0.035, pad=0.02)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=14, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def make_dataset(args, split: str, limit: int = 0):
    return MVTec3DUnsupDataset(
        root=args.data_root, class_name=args.class_name, split=split,
        patch_size=args.patch_size, out_hw=tuple(args.native_hw),
        max_tokens=args.max_tokens, max_points=args.max_points,
        train_mask=False, seed=args.seed, limit_samples=limit,
        remove_plane=args.remove_plane,
    )


def make_loader(dataset):
    return DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=collate_mvtec3d_unsup, pin_memory=False,
    )


def feature_maps(out, batch):
    geom_rec = out["geom_rec"].float()
    geom_t = out["geom_target"].float()
    e_geo = (geom_rec - geom_t).abs().mean(0, keepdim=True)
    geom_valid = out.get("geom_valid")
    if geom_valid is not None:
        e_geo = e_geo * geom_valid.float()
    e_tex = (out["tex_rec"].float() - out["tex_target"].float()).abs().mean(
        0, keepdim=True
    )
    e_tex = e_tex * batch["fg_mask"].float()
    e_sem = 1.0 - F.cosine_similarity(
        out["sem_rec"].float(), out["sem_target"].float(), dim=1,
    ).unsqueeze(1)
    e_sem = F.interpolate(
        e_sem, size=batch["rgb_target"].shape[-2:], mode="bilinear",
        align_corners=False,
    )
    return e_geo, e_tex, e_sem


def collect_stats(args, loader, model, adapter, device):
    sums = {k: 0.0 for k in ("geo", "tex", "sem")}
    sqs = {k: 0.0 for k in ("geo", "tex", "sem")}
    counts = {k: 0 for k in ("geo", "tex", "sem")}
    with torch.no_grad():
        for step, raw in enumerate(loader):
            batch = move_batch(raw, device)
            clean = adapter_forward(adapter, batch, clean=True)
            patches = adapter_forward(adapter, batch, clean=False)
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
            e_geo, e_tex, e_sem = feature_maps(out, batch)
            for key, val in (
                ("geo", e_geo),
                ("tex", e_tex),
                ("sem", e_sem),
            ):
                v = val.detach().float().reshape(-1)
                v = v[torch.isfinite(v)]
                sums[key] += float(v.sum())
                sqs[key] += float((v * v).sum())
                counts[key] += int(v.numel())
            if (step + 1) % 4 == 0:
                print(f"[calib] {step + 1}/{len(loader)}", flush=True)
    stats = {}
    for key in ("geo", "tex", "sem"):
        n = max(counts[key], 1)
        mean = sums[key] / n
        var = max(sqs[key] / n - mean * mean, 1e-8)
        stats[key] = {"mean": float(mean), "std": float(np.sqrt(var))}
    return stats


def main() -> None:
    args = build_parser().parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable; using CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    dataset = make_dataset(args, args.split)
    dataset = balanced_subset(dataset, args.limit_samples)
    H, W = dataset.out_hw
    gy, gx = H // args.patch_size, W // args.patch_size
    loader = make_loader(dataset)

    extractor = PatchFeatureExtractor(
        device=device, rgb_ckpt_path=args.rgb_ckpt,
        point_ckpt_path=args.point_ckpt,
        finetune_point_blocks=0, finetune_point_stem=False,
    )
    adapter = NativeAdapter(
        extractor, patch_size=args.patch_size, grid_size=(gy, gx),
        native_hw=(H, W), quality_radius=1, point_norm=args.point_norm,
        point_scale=args.point_scale,
    ).to(device)
    extractor.eval(); adapter.eval()
    model = UnsupPureDualUNet(
        patch_size=args.patch_size, recon_mode=args.recon_mode,
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[ckpt] missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = Path(args.calib_json) if args.calib_json else (
        out_dir / "calib_stats.json"
    )
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        print(f"[calib] loaded {stats_path}")
    elif args.recon_mode != "pixel":
        try:
            calib_ds = make_dataset(args, args.calib_split, args.calib_samples)
            calib_loader = make_loader(calib_ds)
            stats = collect_stats(args, calib_loader, model, adapter, device)
            stats_path.write_text(
                json.dumps(stats, indent=2) + "\n", encoding="utf-8",
            )
            print(f"[calib] wrote {stats_path}")
        except Exception as exc:
            print(f"[warn] calibration failed ({exc}); fallback mean=0 std=1")
            stats = {k: {"mean": 0.0, "std": 1.0} for k in ("geo", "tex", "sem")}
    else:
        stats = {k: {"mean": 0.0, "std": 1.0} for k in ("geo", "tex", "sem")}

    rows, image_scores, image_labels = [], [], []
    pixel_scores, pixel_labels, maps, gts = [], [], [], []
    saved_anom = saved_good = 0

    with torch.no_grad():
        for step, raw in enumerate(loader):
            batch = move_batch(raw, device)
            clean = adapter_forward(adapter, batch, clean=True)
            patches = adapter_forward(adapter, batch, clean=False)
            out = model(
                patches["rgb_tokens"], patches["pt_tokens"],
                patches["patch_coords"], patches["token_mask"],
                patches["token_has_point"], patches["grid_size"],
                pt_geom_tokens=patches["pt_geom_tokens"],
                quality=patches["s_P"], r_p=patches["r_P"],
                rgb_patches=patches["rgb_patches"],
                num_samples=args.num_samples,
                point_geom=patches["point_geom"],
                point_uv=patches["point_uv"],
                point_valid=patches["point_valid"],
                clean_tokens=clean,
                clean_rgb_patches=clean["rgb_patches"],
                clean_point_geom=clean["point_geom"],
                clean_point_uv=clean["point_uv"],
                clean_point_valid=clean["point_valid"],
            )
            if args.recon_mode == "pixel":
                e2d = (out["rgb_rec_mean"] - batch["rgb_target"]).abs().mean(
                    1, keepdim=True
                )
                e3d = (out["depth_rec_mean"] - batch["depth_target"]).abs() * \
                    batch["depth_valid"]
                std = out["rgb_rec_std"].mean(1, keepdim=True)
                anom = (e2d + out["w1"] * e3d) / (std + 0.1)
            else:
                e_geo, e_tex, e_sem = feature_maps(out, batch)
                def norm(x, key):
                    return (x - stats[key]["mean"]) / max(stats[key]["std"], 1e-6)
                anom = (
                    out["w1"] * norm(e_geo, "geo")
                    + norm(e_tex, "tex")
                    + norm(e_sem, "sem")
                )

            oh = int(batch["orig_height"][0]); ow = int(batch["orig_width"][0])
            a = anom[0, 0, :oh, :ow].cpu().numpy()
            fg = batch["fg_mask"][0, 0, :oh, :ow].cpu().numpy() > 0.5
            gt = batch["gt_mask"][0, 0, :oh, :ow].cpu().numpy() > 0.5
            w1 = out["w1"][0, 0, :oh, :ow].cpu().numpy()
            score = float(a[fg].max()) if fg.any() else float(a.max())
            label = int(batch["label"][0])
            image_scores.append(score); image_labels.append(label)
            pixel_scores.append(a.reshape(-1)); pixel_labels.append(gt.reshape(-1))
            maps.append(a); gts.append(gt.astype(np.float32))
            rows.append({
                "sample": batch["sample_id"][0], "label": label,
                "image_score": score,
                "defect_pixels": int(gt.sum()),
                "anomaly_fg_mean": float(a[fg].mean()) if fg.any() else 0.0,
            })

            if label == 1 and saved_anom < 2:
                rgb = denorm_rgb(batch["rgb_target"][0, :, :oh, :ow])
                save_diagnostic(
                    out_dir / f"diag_anomaly_{step:03d}.png",
                    rgb, gt.astype(np.float32), w1, a,
                    f"{args.class_name} | {batch['sample_id'][0]} | anomaly",
                )
                saved_anom += 1
            if label == 0 and saved_good < 1:
                rgb = denorm_rgb(batch["rgb_target"][0, :, :oh, :ow])
                save_diagnostic(
                    out_dir / f"diag_good_{step:03d}.png",
                    rgb, gt.astype(np.float32), w1, a,
                    f"{args.class_name} | {batch['sample_id'][0]} | good",
                )
                saved_good += 1
            print(
                f"[eval {step + 1}/{len(dataset)}] "
                f"{batch['sample_id'][0]} label={label} score={score:.4f}",
                flush=True,
            )

    image_auroc = (
        float(roc_auc_score(image_labels, image_scores))
        if len(set(image_labels)) > 1 else float("nan")
    )
    ps = np.concatenate(pixel_scores)
    pl = np.concatenate(pixel_labels)
    pixel_auroc = (
        float(roc_auc_score(pl, ps))
        if len(np.unique(pl)) > 1 else float("nan")
    )
    aupros = {}
    pro_1 = float("nan")
    try:
        for limit in (0.3, 0.01):
            value, curve = calculate_au_pro(
                gts, maps, integration_limit=limit, num_thresholds=1000,
            )
            aupros[f"{limit:g}"] = float(value)
            if abs(limit - 0.01) < 1e-12:
                pro_1 = float(np.interp(
                    0.01, np.asarray(curve[0]), np.asarray(curve[1])
                ))
    except Exception as exc:
        print("[warn] AUPRO failed:", exc)

    metrics = {
        "class": args.class_name, "split": args.split,
        "checkpoint": args.checkpoint,
        "recon_mode": args.recon_mode,
        "n_samples": len(dataset),
        "calib": stats,
        "image_auroc": image_auroc,
        "pixel_auroc": pixel_auroc,
        "aupro": aupros.get("0.3", float("nan")),
        "aupro_0.3": aupros.get("0.3", float("nan")),
        "aupro_0.01": aupros.get("0.01", float("nan")),
        "pro_1pct": pro_1,
        "aupro_limit": 0.3,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()