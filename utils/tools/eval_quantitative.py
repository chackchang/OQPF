"""Quantitative evaluation for the pure dual-stream OQ-PF model.

Reports, on the validation split and an optional test board:

1. per-class Dice / Precision / Recall for the image head (image-only,
   point-only and full multimodal), plus foreground macro Dice;
2. depression (class 2) instance-level detection recall / precision and
   false positives per frame;
3. same-checkpoint ablation of image-only vs point-only vs full fusion;
4. token compression, per-frame latency and peak VRAM.

Example
-------
    python utils/tools/eval_quantitative.py \
        --checkpoint checkpoints/oqpf_pure_dual_generalize/best.pt \
        --val-root datasets/waam_r8 --val-split val \
        --test-root datasets/test_20261203 --test-split "" \
        --device cuda --num-samples 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import cv2
import numpy as np
import torch
from PIL import Image

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes

import train as train_mod


MODES = ("image_only", "point_only", "full")
MODE_LABEL = {
    "image_only": "图像单模态",
    "point_only": "点云单模态",
    "full": "完整融合",
}
FG_CLASSES = (1, 2, 3, 4)


def _jsonable(value):
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=str)
    p.add_argument("--classes", default=str(CLASSES_PATH), type=str)
    p.add_argument("--val-root", default="datasets/waam_r8", type=str)
    p.add_argument("--val-split", default="val", type=str)
    p.add_argument("--test-root", default="datasets/test_20261203", type=str)
    p.add_argument("--test-split", default="", type=str)
    p.add_argument("--skip-test", action="store_true")
    p.add_argument("--device", default="cuda", type=str)
    p.add_argument("--num-samples", default=None, type=int,
                   help="MC style samples (default: checkpoint value)")
    p.add_argument("--iou-thresh", default=0.25, type=float,
                   help="IoU threshold for instance matching")
    p.add_argument("--instance-min-area", default=0, type=int,
                   help="ignore GT/pred components smaller than this")
    p.add_argument("--limit-frames", default=0, type=int,
                   help="debug: only the first N frames per split")
    p.add_argument("--out-json", default="reports/quant_eval.json", type=str)
    p.add_argument("--out-md", default="reports/quant_eval.md", type=str)
    return p


def _fill_model_args(namespace: argparse.Namespace) -> argparse.Namespace:
    defaults = {
        "patch_size": 8,
        "roi_dilate": 2,
        "max_tokens": 8192,
        "max_points": 32768,
        "roi_mode": "per_instance",
        "roi_class": 1,
        "point_include_background": True,
        "quality_radius": 1,
        "point_norm": "pca_fixed",
        "point_scale": [50.0, 50.0, 5.0],
        "style_dim": 32,
        "num_classes": 5,
        "rgb_backbone": "vit_base_patch8_224_dino",
        "rgb_ckpt": "",
        "rgb_pretrained": True,
        "xyz_backbone": "Point_MAE",
        "group_size": 64,
        "num_group": 2048,
        "point_ckpt": "checkpoints/pointmae_pretrain.pth",
        "point_pretrained": True,
        "finetune_point_blocks": 6,
        "finetune_point_stem": True,
        "w_seg": 2.0,
        "w_quality": 2.0,
        "w_kl_style": 0.005,
        "pt_balance_ratio": 0.0,
        "pt_rare_classes": [2, 3, 4],
        "img_class_weights": None,
        "pt_class_weights": None,
        "num_samples": 4,
    }
    for key, value in defaults.items():
        if not hasattr(namespace, key) or getattr(namespace, key) is None:
            setattr(namespace, key, value)
    return namespace


def _load_gt(sample_dir: Path) -> np.ndarray:
    for name in ("label.png", "label.tif", "label.tiff", "img_label.png"):
        path = sample_dir / name
        if path.is_file():
            return np.asarray(Image.open(path).convert("L"))
    raise FileNotFoundError(f"no label image in {sample_dir}")


def confusion_np(pred: np.ndarray, target: np.ndarray, n_cls: int,
                 valid: np.ndarray | None = None) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.int64).reshape(-1)
    target = np.asarray(target, dtype=np.int64).reshape(-1)
    mask = (target >= 0) & (target < n_cls)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool).reshape(-1)
    idx = np.bincount(
        n_cls * target[mask] + pred[mask], minlength=n_cls * n_cls
    )
    return idx.reshape(n_cls, n_cls).astype(np.float64)


def pixel_metrics(cm: np.ndarray, names: list[str]) -> dict:
    n_cls = cm.shape[0]
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / np.maximum(tp + fn, 1.0)
    dice = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1.0)
    iou = tp / np.maximum(tp + fp + fn, 1.0)
    support = cm.sum(1)
    per_class = []
    for c in range(n_cls):
        per_class.append({
            "class": c,
            "name": names[c] if c < len(names) else str(c),
            "support": int(support[c]),
            "predicted": int(cm[:, c].sum()),
            "precision": float(prec[c]),
            "recall": float(rec[c]),
            "dice": float(dice[c]),
            "iou": float(iou[c]),
        })
    present = [c for c in range(1, n_cls) if support[c] > 0]
    macro = {
        "n_present": len(present),
        "classes": [int(c) for c in present],
        "precision": float(np.mean(prec[present])) if present else float("nan"),
        "recall": float(np.mean(rec[present])) if present else float("nan"),
        "dice": float(np.mean(dice[present])) if present else float("nan"),
        "iou": float(np.mean(iou[present])) if present else float("nan"),
    }
    return {"per_class": per_class, "macro_fg": macro}


def instance_metrics(gt: np.ndarray, pred: np.ndarray, cls: int = 2,
                     iou_thresh: float = 0.25, min_area: int = 0) -> dict:
    gt_mask = (gt == cls).astype(np.uint8)
    pred_mask = (pred == cls).astype(np.uint8)
    ng, gt_lab, gt_stats, gt_cent = cv2.connectedComponentsWithStats(
        gt_mask, connectivity=8
    )
    npd, pd_lab, pd_stats, pd_cent = cv2.connectedComponentsWithStats(
        pred_mask, connectivity=8
    )
    gt_ids = [i for i in range(1, ng)
              if int(gt_stats[i, cv2.CC_STAT_AREA]) >= int(min_area)]
    pd_ids = [i for i in range(1, npd)
              if int(pd_stats[i, cv2.CC_STAT_AREA]) >= int(min_area)]

    matched_gt: set[int] = set()
    matched_pd: set[int] = set()
    iou_pairs = []
    h, w = gt.shape

    def _center_hit(mask_label: np.ndarray, other_label: np.ndarray,
                    centroid) -> int | None:
        cx = int(round(float(centroid[0])))
        cy = int(round(float(centroid[1])))
        if not (0 <= cx < w and 0 <= cy < h):
            return None
        j = int(other_label[cy, cx])
        return j if j > 0 else None

    # One-to-one greedy IoU matching (largest overlap first).
    joint = np.bincount(
        gt_lab.ravel().astype(np.int64) * npd
        + pd_lab.ravel().astype(np.int64),
        minlength=ng * npd,
    ).reshape(ng, npd)
    pairs = []
    for i in gt_ids:
        gt_area = int(gt_stats[i, cv2.CC_STAT_AREA])
        for j in pd_ids:
            inter = int(joint[i, j])
            if inter == 0:
                continue
            union = gt_area + int(pd_stats[j, cv2.CC_STAT_AREA]) - inter
            iou = inter / max(union, 1)
            if iou > float(iou_thresh):
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    for iou, i, j in pairs:
        if i in matched_gt or j in matched_pd:
            continue
        matched_gt.add(i)
        matched_pd.add(j)
        iou_pairs.append(iou)

    # Centroid-hit fallback for unmatched components, also one-to-one.
    for i in gt_ids:
        if i in matched_gt:
            continue
        j = _center_hit(gt_lab, pd_lab, gt_cent[i])
        if j is not None and j not in matched_pd:
            matched_gt.add(i)
            matched_pd.add(j)
    for j in pd_ids:
        if j in matched_pd:
            continue
        i = _center_hit(pd_lab, gt_lab, pd_cent[j])
        if i is not None and i not in matched_gt:
            matched_pd.add(j)
            matched_gt.add(i)

    n_gt, n_pd = len(gt_ids), len(pd_ids)
    return {
        "gt_instances": n_gt,
        "pred_instances": n_pd,
        "matched_gt": len(matched_gt),
        "matched_pred": len(matched_pd),
        "detection_recall": (len(matched_gt) / n_gt) if n_gt else float("nan"),
        "detection_precision": (len(matched_pd) / n_pd) if n_pd else float("nan"),
        "fp_instances": n_pd - len(matched_pd),
        "mean_matched_iou": float(np.mean(iou_pairs)) if iou_pairs else float("nan"),
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _forward(patches, batch, fusion, mode: str, num_samples: int):
    return fusion(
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
        num_samples=int(num_samples),
        point_feat=patches["point_feat"],
        point_xyz=patches["point_xyz"],
        point_geom=patches["point_geom"],
        point_uv=patches["point_uv"],
        point_token=patches["point_token"],
        point_valid=patches["point_valid"],
        modality=mode,
    )


def _adapter_forward(adapter, batch):
    return adapter(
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


@torch.no_grad()
def run_split(name: str, dataset, split_dir: Path, model_args, device,
              cfg, extractor, adapter, fusion, cli) -> dict:
    from torch.utils.data import DataLoader
    from dataset.native_dataset import collate_native

    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=collate_native, pin_memory=False,
    )
    n_cls = int(model_args.num_classes)
    names = [c.name for c in cfg.sorted_by_priority()]
    num_samples = int(cli.num_samples)

    frames: dict[str, dict] = {}
    roi_cm = {m: np.zeros((n_cls, n_cls), dtype=np.float64) for m in MODES}
    pt_cm = {m: np.zeros((n_cls, n_cls), dtype=np.float64) for m in MODES}
    warm = False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for raw in loader:
        batch = train_mod.move_native(raw, device)
        frame = batch["frames"][0]
        sample_dir = split_dir / frame
        if frame not in frames:
            gt = _load_gt(sample_dir)
            h = int(batch["heights"][0])
            w = int(batch["widths"][0])
            if gt.shape[:2] != (h, w):
                raise ValueError(
                    f"{sample_dir}: label {gt.shape[:2]} != meta {(h, w)}"
                )
            frames[frame] = {
                "gt": gt,
                "valid": np.zeros((h, w), dtype=bool),
                "pred": {m: np.zeros((h, w), dtype=np.uint8) for m in MODES},
                "tokens": 0,
                "rois": 0,
                "adapter_ms": 0.0,
                "fusion_ms": {m: 0.0 for m in MODES},
                "h": h, "w": w,
            }
        info = frames[frame]
        y0, x0 = int(batch["roi_box"][0, 0]), int(batch["roi_box"][0, 1])
        target = batch["roi_label"][0].cpu().numpy()
        rh, rw = int(target.shape[0]), int(target.shape[1])
        valid = target != 255
        info["tokens"] += int(batch["token_mask"][0].sum())
        info["rois"] += 1

        if not warm:
            warm_patches = _adapter_forward(adapter, batch)
            _forward(warm_patches, batch, fusion, "full", num_samples)
            warm = True

        _synchronize(device)
        t0 = time.perf_counter()
        patches = _adapter_forward(adapter, batch)
        _synchronize(device)
        info["adapter_ms"] += (time.perf_counter() - t0) * 1000.0

        for mode in MODES:
            _synchronize(device)
            t0 = time.perf_counter()
            out = _forward(patches, batch, fusion, mode, num_samples)
            _synchronize(device)
            info["fusion_ms"][mode] += (time.perf_counter() - t0) * 1000.0

            pred = out["img_logits"][0].argmax(0).cpu().numpy().astype(np.uint8)
            pred = pred[:rh, :rw]
            ys, xs = y0 * int(model_args.patch_size), x0 * int(model_args.patch_size)
            crop = info["pred"][mode][ys:ys + rh, xs:xs + rw]
            crop[valid] = pred[valid]
            info["valid"][ys:ys + rh, xs:xs + rw][valid] = True
            roi_cm[mode] += confusion_np(pred, target, n_cls, valid)

            for logits, point_target, point_mask in zip(
                out["pt_logits"], batch["point_labels"], batch["point_valid"]
            ):
                if logits.shape[1] == 0:
                    continue
                pt_pred = logits[0].argmax(-1).cpu().numpy()
                pt_cm[mode] += confusion_np(
                    pt_pred, point_target.cpu().numpy(), n_cls,
                    point_mask.cpu().numpy(),
                )
            del out

    frame_cm = {m: np.zeros((n_cls, n_cls), dtype=np.float64) for m in MODES}
    instance = {m: {
        "gt_instances": 0, "pred_instances": 0,
        "matched_gt": 0, "matched_pred": 0,
    } for m in MODES}
    token_ratios, frame_ms = [], {m: [] for m in MODES}
    n_frames = max(len(frames), 1)

    for info in frames.values():
        valid = info["valid"]
        gt = info["gt"]
        p = int(model_args.patch_size)
        grid_tokens = (info["h"] // p) * (info["w"] // p)
        token_ratios.append(info["tokens"] / max(grid_tokens, 1))
        for mode in MODES:
            pred = info["pred"][mode]
            frame_cm[mode] += confusion_np(pred[valid], gt[valid], n_cls)
            inst = instance_metrics(
                gt, pred, cls=2, iou_thresh=float(cli.iou_thresh),
                min_area=int(cli.instance_min_area),
            )
            for key in ("gt_instances", "pred_instances",
                        "matched_gt", "matched_pred"):
                instance[mode][key] += int(inst[key])
            frame_ms[mode].append(
                info["adapter_ms"] + info["fusion_ms"][mode]
            )

    pixel = {m: pixel_metrics(roi_cm[m], names) for m in MODES}
    pixel_frame = {m: pixel_metrics(frame_cm[m], names) for m in MODES}
    point_head = {m: pixel_metrics(pt_cm[m], names) for m in MODES}
    inst_summary = {}
    for mode in MODES:
        d = instance[mode]
        n_gt = d["gt_instances"]
        n_pd = d["pred_instances"]
        inst_summary[mode] = {
            **d,
            "detection_recall": (d["matched_gt"] / n_gt) if n_gt else float("nan"),
            "detection_precision": (d["matched_pred"] / n_pd) if n_pd else float("nan"),
            "fp_per_image": (n_pd - d["matched_pred"]) / n_frames,
        }

    peak_gb = float("nan")
    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    return {
        "split": name,
        "n_frames": len(frames),
        "n_rois": sum(v["rois"] for v in frames.values()),
        "pixel_roi": pixel,
        "pixel_frame": pixel_frame,
        "point_head": point_head,
        "instance_class2": inst_summary,
        "efficiency": {
            "mean_token_ratio": float(np.mean(token_ratios)),
            "mean_token_percent": float(np.mean(token_ratios) * 100.0),
            "compression_ratio": float(1.0 / np.mean(token_ratios))
            if np.mean(token_ratios) > 0 else float("inf"),
            "mean_frame_ms": {m: float(np.mean(frame_ms[m])) for m in MODES},
            "mean_roi_tokens": float(sum(v["tokens"] for v in frames.values())
                                     / max(sum(v["rois"] for v in frames.values()), 1)),
            "peak_vram_gb": peak_gb,
            "device": str(device),
        },
    }


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(value):
        return "-"
    return f"{value:.{digits}f}"


def _rel(full: float, base: float) -> str:
    if full is None or base is None or np.isnan(base) or base == 0:
        return "-"
    return f"{(full - base) / base * 100.0:+.1f}%"


def render_markdown(results: list[dict], cli) -> str:
    lines = [
        "# OQ-PF 量化评估汇总",
        "",
        f"- checkpoint: `{cli.checkpoint}`",
        "- device: `{}`; MC samples: {}".format(cli.device, cli.num_samples),
        f"- instance matching: IoU > {cli.iou_thresh} or centroid hit",
        "- predictions are raw argmax (no morphology / border suppression)",
        "",
    ]
    for res in results:
        lines.append(f"## {res['split']} split "
                     f"({res['n_frames']} frames / {res['n_rois']} RoIs)")
        lines.append("")
        lines.append("### 1. 像素级逐类指标（帧级拼接，有效 RoI 区域，图像头）")
        lines.append("")
        lines.append("| class | 图像单模态 D / P / R | 点云单模态 D / P / R | 完整融合 D / P / R | support |")
        lines.append("|---|---|---|---|---|")
        for idx, cid in enumerate(FG_CLASSES):
            if cid >= len(res["pixel_frame"]["full"]["per_class"]):
                continue
            row = []
            for mode in MODES:
                pc = res["pixel_frame"][mode]["per_class"][cid]
                row.append(
                    f"{_fmt(pc['dice'], 3)} / {_fmt(pc['precision'], 3)} / "
                    f"{_fmt(pc['recall'], 3)}"
                )
            sup = res["pixel_frame"]["full"]["per_class"][cid]["support"]
            cname = res["pixel_frame"]["full"]["per_class"][cid]["name"]
            lines.append(f"| {cid} {cname} | " + " | ".join(row) + f" | {sup} |")
        lines.append("")

        lines.append("### 2. 前景宏平均与消融相对提升")
        lines.append("")
        lines.append("| metric | 图像单模态 | 点云单模态 | 完整融合 | 融合 vs 图像 | 融合 vs 点云 |")
        lines.append("|---|---|---|---|---|---|")
        for key, label in (("dice", "Foreground Mean Dice"),
                           ("precision", "Macro Precision"),
                           ("recall", "Macro Recall"),
                           ("iou", "Macro IoU")):
            vals = [res["pixel_frame"][m]["macro_fg"][key] for m in MODES]
            lines.append(
                f"| {label} | {_fmt(vals[0])} | {_fmt(vals[1])} | "
                f"{_fmt(vals[2])} | {_rel(vals[2], vals[0])} | "
                f"{_rel(vals[2], vals[1])} |"
            )
        lines.append(
            f"| 前景类别数 | "
            + " | ".join(str(res['pixel_frame'][m]['macro_fg']['n_present'])
                         for m in MODES)
            + " | | |"
        )
        lines.append("")

        dep = [res["pixel_frame"][m]["per_class"][2] for m in MODES]
        lines.append("### 3. 凹陷（class 2）像素召回与实例检出")
        lines.append("")
        lines.append("| metric | 图像单模态 | 点云单模态 | 完整融合 | 融合 vs 图像 | 融合 vs 点云 |")
        lines.append("|---|---|---|---|---|---|")
        for key, label in (("recall", "凹陷像素 Recall"),
                           ("dice", "凹陷像素 Dice")):
            vals = [d[key] for d in dep]
            lines.append(
                f"| {label} | {_fmt(vals[0])} | {_fmt(vals[1])} | "
                f"{_fmt(vals[2])} | {_rel(vals[2], vals[0])} | "
                f"{_rel(vals[2], vals[1])} |"
            )
        for key, label in (("detection_recall", "实例级检出率"),
                           ("detection_precision", "实例级精确率"),
                           ("fp_per_image", "每帧误报数")):
            vals = [res["instance_class2"][m][key] for m in MODES]
            lines.append(
                f"| {label} | {_fmt(vals[0])} | {_fmt(vals[1])} | "
                f"{_fmt(vals[2])} | {_rel(vals[2], vals[0])} | "
                f"{_rel(vals[2], vals[1])} |"
            )
        gt_n = res["instance_class2"]["full"]["gt_instances"]
        pr_n = res["instance_class2"]["full"]["pred_instances"]
        lines.append(
            f"| GT 实例数 | {gt_n} | {gt_n} | {gt_n} | - | - |"
        )
        lines.append(
            f"| 预测实例数 | "
            f"{res['instance_class2']['image_only']['pred_instances']} | "
            f"{res['instance_class2']['point_only']['pred_instances']} | "
            f"{pr_n} | - | - |"
        )
        if gt_n == 0:
            lines.append("")
            lines.append("> 注：该 split 的 GT 不含凹陷标注，实例检出率不可用；"
                         "预测出的凹陷全部计为误报。")
        lines.append("")

        lines.append("### 4. 点云头逐点指标（完整融合）")
        lines.append("")
        lines.append("| class | Dice | Precision | Recall | support |")
        lines.append("|---|---|---|---|---|")
        for cid in FG_CLASSES:
            pc = res["point_head"]["full"]["per_class"][cid]
            lines.append(
                f"| {cid} {pc['name']} | {_fmt(pc['dice'], 3)} | "
                f"{_fmt(pc['precision'], 3)} | {_fmt(pc['recall'], 3)} | "
                f"{pc['support']} |"
            )
        lines.append(f"| **Foreground Mean Dice** | "
                     f"{_fmt(res['point_head']['full']['macro_fg']['dice'], 3)} | "
                     f"{_fmt(res['point_head']['full']['macro_fg']['precision'], 3)} | "
                     f"{_fmt(res['point_head']['full']['macro_fg']['recall'], 3)} | - |")
        lines.append("")

        eff = res["efficiency"]
        lines.append("### 5. 计算效率")
        lines.append("")
        lines.append("| metric | value |")
        lines.append("|---|---|")
        lines.append(f"| 平均 Token 占比 | {_fmt(eff['mean_token_percent'], 2)}% |")
        lines.append(f"| 压缩率（全图/实际） | {_fmt(eff['compression_ratio'], 1)}x |")
        lines.append(f"| 平均每 RoI Token 数 | {_fmt(eff['mean_roi_tokens'], 0)} |")
        lines.append(f"| 单帧耗时（完整融合） | {_fmt(eff['mean_frame_ms']['full'], 1)} ms |")
        lines.append(f"| 单帧耗时（图像单模态） | {_fmt(eff['mean_frame_ms']['image_only'], 1)} ms |")
        lines.append(f"| 单帧耗时（点云单模态） | {_fmt(eff['mean_frame_ms']['point_only'], 1)} ms |")
        lines.append(f"| 显存峰值 | {_fmt(eff['peak_vram_gb'], 2)} GB |")
        lines.append("")
    return "\n".join(lines)


@torch.no_grad()
def main() -> None:
    cli = build_parser().parse_args()
    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, falling back to CPU")
        cli.device = "cpu"
    device = torch.device(cli.device)

    cfg = load_classes(cli.classes)
    ckpt = torch.load(cli.checkpoint, map_location="cpu")
    model_args = _fill_model_args(argparse.Namespace(**ckpt.get("args", {})))
    model_args.device = cli.device
    if int(model_args.num_classes) != cfg.num_classes:
        print(f"[warn] checkpoint num_classes={model_args.num_classes} but "
              f"{cli.classes} defines {cfg.num_classes}; using checkpoint head")
    if cli.num_samples is None:
        cli.num_samples = int(getattr(model_args, "num_samples", 4))

    from dataset.native_dataset import NativePatchDataset

    splits = [("val", Path(cli.val_root), cli.val_split)]
    if not cli.skip_test:
        splits.append(("test", Path(cli.test_root), cli.test_split))

    datasets = {}
    split_dirs = {}
    for name, root, split in splits:
        ds = NativePatchDataset(
            root=root,
            split=split,
            patch_size=int(model_args.patch_size),
            roi_dilate=int(model_args.roi_dilate),
            max_tokens=int(model_args.max_tokens),
            max_points=int(model_args.max_points),
            require_label=True,
            seed=int(getattr(model_args, "seed", 0)) + (1 if name == "val" else 2),
            roi_mode=str(model_args.roi_mode),
            roi_class=int(model_args.roi_class),
            point_include_background=bool(model_args.point_include_background),
            augment=False,
        )
        if cli.limit_frames > 0:
            keep = set(ds.samples[:cli.limit_frames])
            ds.samples = [s for s in ds.samples if s in keep]
            ds.items = [it for it in ds.items if it[0] in keep]
        datasets[name] = ds
        split_dirs[name] = root / split

    first = datasets[splits[0][0]]
    meta = first._read_meta(first.samples[0])
    extractor, adapter, fusion, _ = train_mod.build_components_native(
        model_args, device, meta
    )
    train_mod.load_checkpoint(cli.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    adapter.eval()
    fusion.eval()

    results = []
    for name, _, _ in splits:
        print(f"[eval] {name}: {len(datasets[name].samples)} frames, "
              f"{len(datasets[name].items)} RoIs", flush=True)
        res = run_split(
            name, datasets[name], split_dirs[name], model_args, device,
            cfg, extractor, adapter, fusion, cli,
        )
        results.append(res)
        print(f"[eval] {name} done", flush=True)

    out_json = Path(cli.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            _jsonable({
                "checkpoint": cli.checkpoint,
                "device": cli.device,
                "num_samples": cli.num_samples,
                "iou_thresh": cli.iou_thresh,
                "splits": results,
            }),
            indent=2, ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    md = render_markdown(results, cli)
    out_md = Path(cli.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"[eval] wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()