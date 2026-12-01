"""Detailed point-head metrics for one native validation frame.

Reports, over all valid points:
  * per-class precision / recall / IoU on the full label set
  * macro averages over classes present in the ground truth
  * binary foreground (label > 0) precision / recall / IoU

Example::

    venv\\Scripts\\python.exe utils/eval_point_detail.py \
        --checkpoint checkpoints/oqpf_v7/best.pt \
        --split val --frame frame_0019 \
        --out-json checkpoints/oqpf_v7/point_frame_0019.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes
from dataset.native_dataset import NativePatchDataset, collate_native
import infer as infer_mod
import train as train_mod


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Detailed point metrics")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="datasets/waam_official")
    p.add_argument("--split", default="val")
    p.add_argument("--frame", default="")
    p.add_argument("--classes", default=str(CLASSES_PATH))
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-json", default="")
    return p


def _prf(cm: np.ndarray) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom_p = np.clip(tp + fp, 1.0, None)
    denom_r = np.clip(tp + fn, 1.0, None)
    denom_i = np.clip(tp + fp + fn, 1.0, None)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / denom_p,
        "recall": tp / denom_r,
        "iou": tp / denom_i,
        "support": cm.sum(1),
    }


def _binary_fg(pred: np.ndarray, target: np.ndarray) -> dict:
    p = pred > 0
    t = target > 0
    tp = int(np.sum(p & t))
    fp = int(np.sum(p & ~t))
    fn = int(np.sum(~p & t))
    tn = int(np.sum(~p & ~t))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall,
        "iou": iou, "f1": f1, "accuracy": acc,
    }


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_classes(args.classes)
    n_cls = cfg.num_classes
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA unavailable; using CPU")
        device = torch.device("cpu")

    try:  # torch >= 2.0
        ckpt = torch.load(args.checkpoint, map_location="cpu",
                          weights_only=False)
    except TypeError:  # torch 1.13 (no weights_only argument)
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    model_args = infer_mod._fill_missing_args(
        argparse.Namespace(**ckpt.get("args", {})), n_cls
    )
    model_args.device = str(device)

    ds = NativePatchDataset(
        args.data_root, args.split,
        patch_size=int(model_args.patch_size),
        roi_dilate=int(model_args.roi_dilate),
        max_tokens=int(model_args.max_tokens),
        max_points=int(model_args.max_points),
        roi_mode=getattr(model_args, "roi_mode", "per_instance"),
        roi_class=getattr(model_args, "roi_class", 1),
        point_include_background=getattr(
            model_args, "point_include_background", False
        ),
    )
    meta = ds._read_meta(ds.samples[0])
    extractor, adapter, fusion, _ = train_mod.build_components_native(
        model_args, device, meta
    )
    train_mod.load_checkpoint(args.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    fusion.eval()

    items = [
        i for i, (path, _) in enumerate(ds.items)
        if not args.frame or path.name == args.frame
    ]
    if not items:
        raise FileNotFoundError(
            f"frame {args.frame!r} not found in {ds.split_dir}"
        )

    cm = np.zeros((n_cls, n_cls), dtype=np.float64)
    pred_counts = np.zeros(n_cls, dtype=np.int64)
    target_counts = np.zeros(n_cls, dtype=np.int64)
    pred_all: list[np.ndarray] = []
    target_all: list[np.ndarray] = []
    n_points = 0
    for idx in items:
        batch = train_mod.move_native(collate_native([ds[idx]]), device)
        with torch.no_grad():
            out, _ = train_mod.run_forward_native(
                batch, extractor, adapter, fusion, device, model_args,
                sample=False,
            )
        logits = out["pt_logits"][0][0].float()
        target = batch["point_labels"][0].long()
        mask = batch["point_valid"][0].bool()
        if logits.shape[0] == 0:
            print(f"[skip] {ds.items[idx][0].name} roi={ds.items[idx][1]} "
                  "(point branch skipped)")
            continue
        pred = logits.argmax(-1)
        cm += train_mod.confusion(
            pred, target, n_cls, valid=mask
        ).cpu().numpy()
        pred_np = pred[mask].cpu().numpy()
        target_np = target[mask].cpu().numpy()
        pred_all.append(pred_np)
        target_all.append(target_np)
        pred_counts += np.bincount(pred_np, minlength=n_cls)
        target_counts += np.bincount(target_np, minlength=n_cls)
        n_points += int(mask.sum())

    stats = _prf(cm)
    present = stats["support"] > 0
    macro_p = float(stats["precision"][present].mean()) if present.any() else 0.0
    macro_r = float(stats["recall"][present].mean()) if present.any() else 0.0
    macro_i = float(stats["iou"][present].mean()) if present.any() else 0.0
    macro_f1 = float(
        (2 * stats["tp"] / np.clip(
            2 * stats["tp"] + stats["fp"] + stats["fn"], 1.0, None
        ))[present].mean()
    ) if present.any() else 0.0

    # Binary foreground uses the same valid-point mask.
    if pred_all:
        pred_flat = np.concatenate(pred_all)
        target_flat = np.concatenate(target_all)
    else:
        pred_flat = np.zeros(0, dtype=np.int64)
        target_flat = np.zeros(0, dtype=np.int64)
    fg = _binary_fg(pred_flat, target_flat)

    per_class = []
    for c in range(n_cls):
        per_class.append({
            "class": c,
            "name": cfg.name_of(c),
            "support": int(stats["support"][c]),
            "predicted": int(pred_counts[c]),
            "tp": int(stats["tp"][c]),
            "fp": int(stats["fp"][c]),
            "fn": int(stats["fn"][c]),
            "precision": float(stats["precision"][c]),
            "recall": float(stats["recall"][c]),
            "iou": float(stats["iou"][c]),
            "f1": float(
                2 * stats["tp"][c] / max(
                    2 * stats["tp"][c] + stats["fp"][c] + stats["fn"][c], 1.0
                )
            ),
        })

    result = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "frame": args.frame,
        "items": len(items),
        "points": int(n_points),
        "all_point": {
            "macro_precision": macro_p,
            "macro_recall": macro_r,
            "macro_iou": macro_i,
            "macro_f1": macro_f1,
            "per_class": per_class,
        },
        "foreground_binary": fg,
        "target_counts": {
            cfg.name_of(c): int(target_counts[c]) for c in range(n_cls)
        },
        "pred_counts": {
            cfg.name_of(c): int(pred_counts[c]) for c in range(n_cls)
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("[saved]", out_path)


if __name__ == "__main__":
    main()
