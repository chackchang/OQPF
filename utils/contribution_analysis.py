"""Private/shared contribution analysis for a trained OQ-PF checkpoint.

Two groups of experiments (no training of the backbone):

1. Inference-time ablation (no retraining)
   normal / zero P_I / zero P_P / zero both, evaluated with the training
   evaluator (frame-level foreground mIoU).  Also reports the L2 energy of the
   decoded shared feature versus the gated private increment on the val split.

2. Linear probing (frozen backbone, 10 epochs per head)
   For {shared (dec_*), private (g_* * P_*), full (F_*)}, attach a fresh
   LayerNorm + linear segmentation head and fit it on the train split, then
   report frame-level foreground mIoU on the val split.

Example::

    python utils/contribution_analysis.py \
        --checkpoint checkpoints/oqpf_v8_maxpool_gate_privreg/best.pt \
        --out runs/contrib_seed0.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))

import train as T
from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes


class Zeroable(nn.Module):
    """Wrap a module and optionally force its output to zero."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.zero = False

    def forward(self, x):
        out = self.module(x)
        return out * 0.0 if self.zero else out


class ImageProbe(nn.Module):
    def __init__(self, dim: int, num_classes: int, patch: int = 8):
        super().__init__()
        self.patch = patch
        self.num_classes = num_classes
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes * patch * patch)

    def forward(self, x):
        b, n, _ = x.shape
        y = self.fc(self.norm(x))
        return y.view(b, n, self.num_classes, self.patch, self.patch)


class PointProbe(nn.Module):
    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        return self.fc(self.norm(x))


def build_args(cli) -> argparse.Namespace:
    try:  # torch >= 2.0
        ckpt = torch.load(cli.checkpoint, map_location="cpu",
                          weights_only=False)
    except TypeError:  # torch 1.13 (no weights_only argument)
        ckpt = torch.load(cli.checkpoint, map_location="cpu")
    cfg = load_classes(cli.classes)
    args = T.parse_args(["--data-root", cli.data_root, "--classes", cli.classes])
    for key, value in ckpt.get("args", {}).items():
        setattr(args, key, value)
    # Analysis-only overrides: same data/split, no batching tricks.
    args.data_root = cli.data_root
    args.classes = cli.classes
    args.num_classes = cfg.num_classes
    args.batch_size = 1
    args.num_workers = 0
    args.limit_batches = 0
    args.device = cli.device
    args.checkpoint = cli.checkpoint
    return args, ckpt


def build_model(args, device):
    train_loader, val_loader, meta = T.build_native_loaders(args)
    extractor, adapter, fusion, criterion = T.build_components_native(
        args, device, meta
    )
    T.load_checkpoint(args.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    adapter.eval()
    fusion.eval()
    return extractor, adapter, fusion, criterion, train_loader, val_loader


def collect_batch_steps(loader, device, limit: int):
    """Yield moved batches (kept separate so ``limit`` is easy to test)."""
    for i, raw in enumerate(loader):
        if limit and i >= limit:
            break
        yield T.move_native(raw, device)


@torch.no_grad()
def evaluate_ablation(loader, extractor, adapter, fusion, criterion, device,
                      args, limit: int):
    old = args.limit_batches
    args.limit_batches = limit
    try:
        return T.evaluate_native(
            loader, extractor, adapter, fusion, criterion, device, args
        )
    finally:
        args.limit_batches = old


@torch.no_grad()
def probe_statistics(loader, extractor, adapter, fusion, device, args,
                     limit: int):
    """Energy ratio of private vs shared, plus cached features for probing."""
    img = {"shared": 0.0, "private": 0.0, "count": 0}
    pt = {"shared": 0.0, "private": 0.0, "count": 0}
    cache = []
    for batch in collect_batch_steps(loader, device, limit):
        out, _ = T.run_forward_native(
            batch, extractor, adapter, fusion, device, args, sample=False
        )
        h, P_I, P_P = out["h"], out["P_I"], out["P_P"]
        g_I = torch.sigmoid(
            fusion.priv_gate_rgb(torch.cat([h, P_I], dim=-1))
        )
        if getattr(fusion, "priv_gate_pt", None) is not None:
            g_P = torch.sigmoid(
                fusion.priv_gate_pt(torch.cat([h, P_P], dim=-1))
            )
        else:
            g_P = torch.zeros_like(P_P)
        dec_I = fusion.dec_rgb(h)
        dec_P = fusion.dec_pt(h)
        priv_I = g_I * P_I
        priv_P = g_P * P_P

        tm = batch["token_mask"].bool()
        hcm = out["has_point_ctx"].bool()
        if bool(tm.any()):
            img["shared"] += float(dec_I[tm].norm(dim=-1).sum())
            img["private"] += float(priv_I[tm].norm(dim=-1).sum())
            img["count"] += int(tm.sum())
        if bool(hcm.any()):
            pt["shared"] += float(dec_P[hcm].norm(dim=-1).sum())
            pt["private"] += float(priv_P[hcm].norm(dim=-1).sum())
            pt["count"] += int(hcm.sum())

        valid = tm[0]
        item = {
            "frame": batch["frames"][0],
            "height": int(batch["heights"][0]),
            "width": int(batch["widths"][0]),
            "box": out["roi_boxes"][0].cpu(),
            "coords": batch["patch_coords"][0].cpu(),
            "mask": valid.cpu(),
            "img_target": batch["img_patch_labels"][0].cpu(),
            "pt_tok": batch["point_token"][0].cpu(),
            "pt_label": batch["point_labels"][0].cpu(),
            "pt_mask": batch["point_valid"][0].cpu(),
            "shared_i": dec_I[0].cpu(),
            "private_i": priv_I[0].cpu(),
            "full_i": (dec_I + priv_I)[0].cpu(),
            "shared_p": dec_P[0].cpu(),
            "private_p": priv_P[0].cpu(),
            "full_p": (dec_P + priv_P)[0].cpu(),
        }
        cache.append(item)
    for key in ("img", "pt"):
        stats = img if key == "img" else pt
        stats["shared_mean"] = stats["shared"] / max(stats["count"], 1)
        stats["private_mean"] = stats["private"] / max(stats["count"], 1)
        stats["ratio_private_shared"] = (
            stats["private_mean"] / max(stats["shared_mean"], 1e-12)
        )
    return {"img": img, "pt": pt}, cache


def _dice_loss(logits, target, num_classes):
    probs = logits.softmax(1)
    if logits.dim() == 4:
        onehot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
    else:
        onehot = F.one_hot(target, num_classes).float()
        dims = (0,)
    inter = (probs * onehot).sum(dims)
    union = probs.sum(dims) + onehot.sum(dims)
    return (1.0 - (2.0 * inter + 1.0) / (union + 1.0)).mean()


def probe_loss(logits, target, weight, num_classes=None):
    if logits.numel() == 0:
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits, target, weight=weight)
    if num_classes is None:
        return ce
    return ce + _dice_loss(logits, target, num_classes)


def train_probe(items, cfg, device, args, epochs: int, lr: float,
                seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    patch = int(getattr(args, "patch_size", 8))
    c = args.num_classes
    img_head = ImageProbe(int(items[0]["full_i"].shape[-1]), c, patch).to(device)
    pt_head = PointProbe(int(items[0]["full_p"].shape[-1]), c).to(device)
    w_img = (torch.tensor(args.img_class_weights, device=device, dtype=torch.float32)
             if getattr(args, "img_class_weights", None) else None)
    w_pt = (torch.tensor(args.pt_class_weights, device=device, dtype=torch.float32)
            if getattr(args, "pt_class_weights", None) else None)
    opt = torch.optim.Adam(
        list(img_head.parameters()) + list(pt_head.parameters()), lr=lr
    )
    for _ in range(epochs):
        random.shuffle(items)
        img_head.train(); pt_head.train()
        for item in items:
            mask = item["mask"]
            if bool(mask.any()):
                feat = item[f"{cfg}_i"][mask].to(device)
                target = item["img_target"][mask].to(device)
                logits = img_head(feat.unsqueeze(0))[0]
                loss = probe_loss(logits, target, w_img, c)
            else:
                loss = None
            tok = item["pt_tok"]
            pm = item["pt_mask"] & (tok >= 0)
            if bool(pm.any()):
                feat_p = item[f"{cfg}_p"].index_select(0, tok.clamp_min(0))
                feat_p = feat_p[pm].to(device)
                target_p = item["pt_label"][pm].to(device)
                logits_p = pt_head(feat_p)
                l_pt = probe_loss(logits_p, target_p, w_pt, c)
                loss = l_pt if loss is None else loss + l_pt
            if loss is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    img_head.eval(); pt_head.eval()
    return img_head, pt_head


@torch.no_grad()
def evaluate_probe(items, cfg, img_head, pt_head, device, args):
    c = args.num_classes
    p = int(getattr(args, "patch_size", 8))
    canvases = {}
    cm_pt = torch.zeros(c, c, dtype=torch.float64)
    for item in items:
        mask = item["mask"]
        if bool(mask.any()):
            feat = item[f"{cfg}_i"][mask].to(device)
            logits = img_head(feat.unsqueeze(0))[0].cpu()
            pred = logits.argmax(1).numpy()             # [M,8,8]
            target = item["img_target"][mask].numpy()
            coords = item["coords"][mask].numpy()
            frame = item["frame"]
            if frame not in canvases:
                h, w = item["height"], item["width"]
                canvases[frame] = (
                    np.zeros((h, w), np.uint8),
                    np.zeros((h, w), np.uint8),
                    np.zeros((h, w), bool),
                )
            pc, gc, vc = canvases[frame]
            for k in range(coords.shape[0]):
                gy, gx = int(coords[k, 0]) * p, int(coords[k, 1]) * p
                pc[gy:gy + p, gx:gx + p] = pred[k]
                gc[gy:gy + p, gx:gx + p] = target[k]
                vc[gy:gy + p, gx:gx + p] = True
        tok = item["pt_tok"]
        pm = item["pt_mask"] & (tok >= 0)
        if bool(pm.any()):
            feat_p = item[f"{cfg}_p"].index_select(0, tok.clamp_min(0))
            feat_p = feat_p[pm].to(device)
            pred_p = pt_head(feat_p).argmax(-1).cpu()
            cm_pt += T.confusion(
                pred_p, item["pt_label"][pm], c,
                valid=torch.ones_like(pred_p, dtype=torch.bool),
            ).cpu()

    cm_img = torch.zeros(c, c, dtype=torch.float64)
    for pc, gc, vc in canvases.values():
        cm_img += T.confusion(
            torch.from_numpy(pc), torch.from_numpy(gc), c,
            valid=torch.from_numpy(vc),
        )
    img_fg, img_f1 = T.miou_f1(cm_img, ignore_background=True)
    pt_fg, pt_f1 = T.miou_f1(cm_pt, ignore_background=True)
    return {
        "fg_img_miou": float(img_fg), "fg_img_f1": float(img_f1),
        "fg_pt_miou": float(pt_fg), "fg_pt_f1": float(pt_f1),
        "fg_miou": 0.5 * (float(img_fg) + float(pt_fg)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "datasets/waam_official"))
    ap.add_argument("--classes", default=str(CLASSES_PATH))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", default=10, type=int)
    ap.add_argument("--lr", default=1e-3, type=float)
    ap.add_argument("--limit-train", default=0, type=int)
    ap.add_argument("--limit-val", default=0, type=int)
    ap.add_argument("--seed", default=0, type=int,
                    help="seed for probe head init/shuffling")
    ap.add_argument("--out", default="", type=str)
    cli = ap.parse_args()

    device = torch.device(
        cli.device if torch.cuda.is_available() or cli.device == "cpu" else "cpu"
    )
    args, _ = build_args(cli)
    extractor, adapter, fusion, criterion, train_loader, val_loader = \
        build_model(args, device)

    # wrap private projections so the ablation can zero them without touching
    # the trained weights
    fusion.private_rgb = Zeroable(fusion.private_rgb)
    if getattr(fusion, "private_pt", None) is not None:
        fusion.private_pt = Zeroable(fusion.private_pt)

    report = {"checkpoint": str(cli.checkpoint), "split": {
        "train": args.train_split, "val": args.val_split}}

    # ---- 1. inference ablation -------------------------------------------
    ablation = {}
    for name, zero_i, zero_p in (
        ("normal", False, False),
        ("zero_P_I", True, False),
        ("zero_P_P", False, True),
        ("zero_both", True, True),
    ):
        fusion.private_rgb.zero = zero_i
        fusion.private_pt.zero = zero_p
        m = evaluate_ablation(
            val_loader, extractor, adapter, fusion, criterion, device,
            args, cli.limit_val,
        )
        ablation[name] = {
            k: m[k] for k in ("fg_miou", "fg_img_miou",
                              "fg_pt_miou", "frame_img_miou", "frame_pt_miou")
        }
        print(f"[ablation] {name}: fg={m['fg_miou']:.4f} "
              f"(img={m['fg_img_miou']:.4f}, pt={m['fg_pt_miou']:.4f})",
              flush=True)
    fusion.private_rgb.zero = False
    fusion.private_pt.zero = False
    report["ablation"] = ablation

    # ---- energy ratio + feature cache ------------------------------------
    energy, val_items = probe_statistics(
        val_loader, extractor, adapter, fusion, device, args, cli.limit_val
    )
    _, train_items = probe_statistics(
        train_loader, extractor, adapter, fusion, device, args, cli.limit_train
    )
    report["energy"] = energy
    print(f"[energy] img shared={energy['img']['shared_mean']:.3f} "
          f"private={energy['img']['private_mean']:.3f} "
          f"ratio={energy['img']['ratio_private_shared']:.3f}", flush=True)
    print(f"[energy] pt  shared={energy['pt']['shared_mean']:.3f} "
          f"private={energy['pt']['private_mean']:.3f} "
          f"ratio={energy['pt']['ratio_private_shared']:.3f}", flush=True)

    # ---- 2. linear probes -------------------------------------------------
    probes = {}
    for cfg in ("shared", "private", "full"):
        img_head, pt_head = train_probe(
            train_items, cfg, device, args, cli.epochs, cli.lr, cli.seed
        )
        res = evaluate_probe(val_items, cfg, img_head, pt_head, device, args)
        probes[cfg] = res
        print(f"[probe:{cfg}] fg={res['fg_miou']:.4f} "
              f"(img={res['fg_img_miou']:.4f}, pt={res['fg_pt_miou']:.4f})",
              flush=True)
    report["probe"] = probes
    report["probe_epochs"] = cli.epochs

    if cli.out:
        Path(cli.out).parent.mkdir(parents=True, exist_ok=True)
        Path(cli.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[saved] {cli.out}", flush=True)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
