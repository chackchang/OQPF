"""Multimodal ablation assets for the v4 best_defect checkpoint.

Runs image-only / point-only / full fusion on the validation and blind test
splits, applies the class-aware post-processing, and writes metrics, full-frame
and RoI-zoom comparison images, and PPT-ready charts.

Example:
    python utils/tools/ablation_ppt_assets.py \
        --checkpoint checkpoints/oqpf_v4_focal_tversky/best_defect.pt \
        --out-dir reports/ablation_ppt_assets --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import train as T
from dataset.classes import load_classes
from dataset.native_dataset import NativePatchDataset, collate_native
from eval_quantitative import (
    _fill_model_args, _jsonable, confusion_np, instance_metrics, pixel_metrics,
)
from infer import postprocess_defects

MODES = ("image_only", "point_only", "full")
MODE_LABEL = {
    "image_only": "Image-Only",
    "point_only": "Point-Only",
    "full": "OQ-PF Fusion (Ours)",
}
COLORS = {
    "image_only": "#2E86DE",   # blue
    "point_only": "#F39C12",   # orange
    "full": "#27AE60",         # green
}
CONF_THRESH = 0.50
MIN_AREA_BY_CLASS = {2: 240, 3: 80, 4: 100}
MIN_AREA_FALLBACK = 120
FONT_PATH = "arial.ttf"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",
                   default="checkpoints/oqpf_v4_focal_tversky/best_defect.pt")
    p.add_argument("--out-dir", default="reports/ablation_ppt_assets")
    p.add_argument("--val-root", default="datasets/waam_r8")
    p.add_argument("--val-split", default="val")
    p.add_argument("--test-root", default="datasets/test_20261203")
    p.add_argument("--test-split", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--num-samples", default=None, type=int)
    return p


def _get_font(size: int):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def _load_gt(directory: Path) -> np.ndarray:
    return np.asarray(Image.open(directory / "label.png").convert("L"))


def _seed_for_item(seed: int, idx: int) -> None:
    value = int(seed) * 100000 + int(idx)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _adapter_forward(adapter, batch):
    return adapter(
        batch["rgb_patches"], batch["patch_coords"], batch["token_mask"],
        batch["points"], batch["point_uv"], batch["point_token"],
        batch["point_labels"], batch["point_valid"],
        img_token_valid=batch["img_token_valid"],
        pt_token_valid=batch["pt_token_valid"],
        points_per_pixel=batch["points_per_pixel"],
    )


def _fusion_forward(fusion, patches, batch, mode: str, num_samples: int):
    return fusion(
        patches["rgb_tokens"], patches["pt_tokens"],
        patches["patch_coords"], patches["token_mask"],
        patches["token_has_point"], patches["grid_size"],
        pt_geom_tokens=patches["pt_geom_tokens"],
        quality=patches["s_P"], r_p=patches["r_P"],
        rgb_patches=patches["rgb_patches"],
        num_samples=int(num_samples),
        point_feat=patches["point_feat"], point_xyz=patches["point_xyz"],
        point_geom=patches["point_geom"], point_uv=patches["point_uv"],
        point_token=patches["point_token"], point_valid=patches["point_valid"],
        modality=mode,
    )


def _confidence_filter(logits: torch.Tensor, thresh: float) -> np.ndarray:
    probs = torch.softmax(logits, dim=0)
    pred = logits.argmax(0)
    conf = probs.gather(0, pred.unsqueeze(0)).squeeze(0)
    normal = logits.clone()
    if normal.shape[0] > 2:
        normal[2:] = -1e4
    normal_pred = normal.argmax(0)
    low = (pred >= 2) & (conf < float(thresh))
    pred = torch.where(low, normal_pred, pred)
    return pred.cpu().numpy().astype(np.uint8)


def _instance_accumulator():
    return {2: {"gt": 0, "pred": 0, "match": 0},
            3: {"gt": 0, "pred": 0, "match": 0},
            4: {"gt": 0, "pred": 0, "match": 0}}


def _add_instance(acc, metrics):
    acc["gt"] += int(metrics["gt_instances"])
    acc["pred"] += int(metrics["pred_instances"])
    acc["match"] += int(metrics["matched_gt"])


def _summarize_instance(acc, n_frames: int):
    gt, pred, match = acc["gt"], acc["pred"], acc["match"]
    return {
        "gt": gt, "pred": pred, "matched": match,
        "recall": (match / gt) if gt else None,
        "precision": (match / pred) if pred else 0.0,
        "fp_per_frame": (pred - match) / max(n_frames, 1),
    }


def run_split(name: str, root: str, split: str, model_args, cfg,
              extractor, adapter, fusion, device, cli) -> dict:
    dataset = NativePatchDataset(
        root=root, split=split,
        patch_size=int(model_args.patch_size),
        roi_dilate=int(model_args.roi_dilate),
        max_tokens=int(model_args.max_tokens),
        max_points=int(model_args.max_points),
        require_label=True, seed=int(cli.seed),
        roi_mode=str(model_args.roi_mode),
        roi_class=int(model_args.roi_class),
        point_include_background=bool(model_args.point_include_background),
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=collate_native, pin_memory=False)
    split_dir = Path(root) / split
    frames: dict[str, dict] = {}
    pred_dir = Path(cli.out_dir) / "preds" / name
    pred_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for item_idx, raw in enumerate(loader):
            batch = T.move_native(raw, device)
            frame = batch["frames"][0]
            h, w = int(batch["heights"][0]), int(batch["widths"][0])
            if frame not in frames:
                frames[frame] = {
                    "gt": _load_gt(split_dir / frame),
                    "canvases": {m: np.zeros((h, w), dtype=np.uint8)
                                 for m in MODES},
                    "h": h, "w": w,
                }
            info = frames[frame]
            patches = _adapter_forward(adapter, batch)
            box = None
            for mode in MODES:
                _seed_for_item(cli.seed, item_idx)
                out = _fusion_forward(
                    fusion, patches, batch, mode, int(cli.num_samples)
                )
                pred = _confidence_filter(out["img_logits"][0], CONF_THRESH)
                box = out["roi_boxes"][0].cpu().numpy().astype(np.int64)
                y0, x0, bh, bw = [int(v) for v in box]
                p = int(model_args.patch_size)
                rh, rw = bh * p, bw * p
                info["canvases"][mode][
                    y0 * p:y0 * p + rh, x0 * p:x0 * p + rw
                ] = pred[:rh, :rw]
                del out
            del patches

    total_cm = {m: np.zeros((cfg.num_classes, cfg.num_classes))
                for m in MODES}
    inst = {m: _instance_accumulator() for m in MODES}
    per_frame = []
    for frame, info in frames.items():
        gt = info["gt"]
        frame_dir = pred_dir / frame
        frame_dir.mkdir(parents=True, exist_ok=True)
        for mode in MODES:
            pred = postprocess_defects(
                info["canvases"][mode], [1, 2], 0, 1, 0,
                MIN_AREA_FALLBACK, MIN_AREA_BY_CLASS,
            )
            Image.fromarray(pred, mode="L").save(frame_dir / f"{mode}.png")
            cm = confusion_np(pred, gt, cfg.num_classes)
            total_cm[mode] += cm
            pm = pixel_metrics(cm, [c.name for c in cfg.sorted_by_priority()])
            row = {
                "split": name, "frame": frame, "mode": mode,
                "fg_dice": pm["macro_fg"]["dice"],
                "fg_iou": pm["macro_fg"]["iou"],
                "dep_iou": pm["per_class"][2]["iou"],
                "dep_recall": pm["per_class"][2]["recall"],
                "dep_precision": pm["per_class"][2]["precision"],
                "lof_iou": pm["per_class"][4]["iou"],
                "bead_iou": pm["per_class"][1]["iou"],
            }
            for cls in (2, 3, 4):
                _add_instance(inst[mode][cls],
                              instance_metrics(gt, pred, cls=cls,
                                               iou_thresh=0.25, min_area=0))
            per_frame.append(row)
    names = [c.name for c in cfg.sorted_by_priority()]
    result = {"split": name, "n_frames": len(frames), "modes": {}}
    for mode in MODES:
        pm = pixel_metrics(total_cm[mode], names)
        modes = {
            "pixel": pm,
            "instance": {
                str(c): _summarize_instance(inst[mode][c], len(frames))
                for c in (2, 3, 4)
            },
        }
        combined = {
            k: sum(inst[mode][c][k] for c in (2, 3, 4))
            for k in ("gt", "pred", "match")
        }
        modes["instance_combined"] = _summarize_instance(combined, len(frames))
        result["modes"][mode] = modes
    result["per_frame"] = per_frame
    return result


def _board_crop(gt: np.ndarray, margin: int = 120):
    ys, xs = np.nonzero(gt > 0)
    if len(ys) == 0:
        return 0, 0, gt.shape[1], gt.shape[0]
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(gt.shape[0], int(ys.max()) + 1 + margin)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(gt.shape[1], int(xs.max()) + 1 + margin)
    return x0, y0, x1, y1


def _panel(img: Image.Image, label: str, width: int = 700,
           title_h: int = 46) -> Image.Image:
    h = max(1, round(img.height * width / img.width))
    img = img.resize((width, h), Image.Resampling.LANCZOS)
    strip = Image.new("RGB", (width, title_h), (30, 30, 30))
    d = ImageDraw.Draw(strip)
    d.text((8, 8), label, fill=(255, 255, 255), font=_get_font(24))
    out = Image.new("RGB", (width, h + title_h), (255, 255, 255))
    out.paste(strip, (0, 0))
    out.paste(img, (0, title_h))
    return out


def _row(panels, gap: int = 8) -> Image.Image:
    w = sum(p.width for p in panels) + gap * (len(panels) - 1)
    h = max(p.height for p in panels)
    out = Image.new("RGB", (w, h), (255, 255, 255))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + gap
    return out


def _sample_panels(split: str, frame: str, cfg, pred_root: Path,
                   sample_dir: Path, crop, panel_w: int):
    rgb = Image.open(sample_dir / "rgb.png").convert("RGB")
    gt = _load_gt(sample_dir)
    lut = cfg.color_lut()
    preds = {
        m: np.asarray(Image.open(pred_root / split / frame / f"{m}.png").convert("L"))
        for m in MODES
    }
    rgb_c = rgb.crop(crop)
    gt_c = Image.fromarray(lut[gt]).crop(crop)
    panels = [
        _panel(rgb_c, "Original RGB", panel_w),
        _panel(gt_c, "Ground Truth", panel_w),
    ]
    for mode in ("image_only", "point_only"):
        color = Image.fromarray(lut[preds[mode]]).crop(crop)
        panels.append(_panel(color, MODE_LABEL[mode], panel_w))
    rgb_np = np.asarray(rgb).astype(np.float32)
    overlay = (rgb_np * 0.5 + lut[preds["full"]].astype(np.float32) * 0.5)
    overlay = Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).crop(crop)
    panels.append(_panel(overlay, MODE_LABEL["full"], panel_w))
    return panels


def make_visuals(results, cfg, out_dir: Path, val_root: str, test_root: str,
                 seed: int):
    pred_root = out_dir / "preds"
    full_dir = out_dir / "visuals_full"
    zoom_dir = out_dir / "visuals_zoom"
    full_dir.mkdir(parents=True, exist_ok=True)
    zoom_dir.mkdir(parents=True, exist_ok=True)
    samples = [
        ("val", "frame_0019", Path(val_root) / "val" / "frame_0019"),
        ("val", "frame_0023", Path(val_root) / "val" / "frame_0023"),
        ("test", "1", Path(test_root) / "1"),
    ]
    panel_w = 700
    rows = []
    for split, frame, sample_dir in samples:
        gt = _load_gt(sample_dir)
        crop = _board_crop(gt, 120)
        panels = _sample_panels(split, frame, cfg, pred_root, sample_dir,
                                crop, panel_w)
        image = _row(panels)
        image.save(full_dir / f"{split}_{frame}_comparison.png",
                   dpi=(300, 300))
        rows.append((f"{split} {frame}", panels))

    # combined overview: header + row labels
    left_w, header_h, gap = 180, 46, 8
    row_images = [_row(p, gap) for _, p in rows]
    W = left_w + max(r.width for r in row_images)
    H = header_h + sum(r.height for r in row_images) + gap * (len(rows) - 1)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for i, label in enumerate(
        ["Original RGB", "Ground Truth", "Image-Only", "Point-Only",
         "OQ-PF Fusion (Ours)"]
    ):
        x = left_w + i * (panel_w + gap)
        d.text((x + 8, 10), label, fill=(30, 30, 30), font=_get_font(24))
    y = header_h
    for row_label, (_, panels) in zip([r[0] for r in rows], rows):
        d.text((8, y + 8), row_label, fill=(30, 30, 30), font=_get_font(22))
        canvas.paste(_row(panels, gap), (left_w, y))
        y += panels[0].height + gap
    canvas.save(full_dir / "combined_overview.png", dpi=(300, 300))

    # zoom crops: val frame_0019 GT C2/C4, plus test predicted C4/C2
    import cv2
    lut = cfg.color_lut()
    zoom_specs = []
    for cls, n_take in ((2, 3), (4, 2)):
        gt = _load_gt(Path(val_root) / "val" / "frame_0019")
        n, lab, stats, cent = cv2.connectedComponentsWithStats(
            (gt == cls).astype(np.uint8), 8
        )
        comps = sorted(
            [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n)],
            reverse=True,
        )[:n_take]
        for rank, (area, i) in enumerate(comps, 1):
            x, y, w, h = [int(v) for v in stats[i, :4]]
            m = 80
            crop = (max(0, x - m), max(0, y - m),
                    min(gt.shape[1], x + w + m), min(gt.shape[0], y + h + m))
            zoom_specs.append(("val", "frame_0019", cls, rank, area, crop))
    # one test crop from the largest predicted C4, fallback C2
    gt_test = _load_gt(Path(test_root) / "1")
    pred_test = np.asarray(
        Image.open(pred_root / "test" / "1" / "full.png").convert("L")
    )
    for cls in (4, 2):
        n, lab, stats, cent = cv2.connectedComponentsWithStats(
            (pred_test == cls).astype(np.uint8), 8
        )
        comps = sorted(
            [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n)],
            reverse=True,
        )
        if comps:
            area, i = comps[0]
            x, y, w, h = [int(v) for v in stats[i, :4]]
            m = 80
            crop = (max(0, x - m), max(0, y - m),
                    min(pred_test.shape[1], x + w + m),
                    min(pred_test.shape[0], y + h + m))
            zoom_specs.append(("test", "1", cls, 1, area, crop))
            break

    for split, frame, cls, rank, area, crop in zoom_specs:
        sample_dir = (Path(val_root) / "val" / frame if split == "val"
                      else Path(test_root) / frame)
        panels = _sample_panels(split, frame, cfg, pred_root, sample_dir,
                                crop, 560)
        image = _row(panels)
        name = f"{split}_{frame}_c{cls}_{rank:02d}_area{area}.png"
        image.save(zoom_dir / name, dpi=(300, 300))


def make_charts(results, out_dir: Path):
    val = results["val"]["modes"]
    chart_dir = out_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    labels = [MODE_LABEL[m] for m in MODES]
    colors = [COLORS[m] for m in MODES]
    modes = list(MODES)

    def values(fn):
        return [fn(val[m]) for m in modes]

    # chart 1
    groups = [
        ("Foreground\nMean Dice", values(lambda v: v["pixel"]["macro_fg"]["dice"])),
        ("Depression\nRecall", values(lambda v: v["pixel"]["per_class"][2]["recall"])),
        ("Depression\nPrecision", values(lambda v: v["pixel"]["per_class"][2]["precision"])),
        ("Unfused\nIoU", values(lambda v: v["pixel"]["per_class"][4]["iou"])),
    ]
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    x = np.arange(len(groups))
    w = 0.24
    for i, (mode, label, color) in enumerate(zip(modes, labels, colors)):
        vals = [g[1][i] for g in groups]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Multimodal Ablation — Core Metrics (Val, 8 frames)",
                 fontsize=15, weight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(chart_dir / "chart1_ablation_metrics.png",
                dpi=300, facecolor="white")
    plt.close(fig)

    # chart 2
    fp = values(lambda v: v["instance_combined"]["fp_per_frame"])
    ip = values(lambda v: v["instance_combined"]["precision"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    for ax, vals, title, ylabel, fmt in (
        (axes[0], fp, "False Positives per Frame", "FP / frame", "{:.2f}"),
        (axes[1], ip, "Defect Instance Precision", "Precision", "{:.3f}"),
    ):
        bars = ax.bar(labels, vals, color=colors, width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01,
                    fmt.format(v), ha="center", va="bottom", fontsize=11)
        ax.set_title(title, fontsize=13, weight="bold")
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelsize=10)
    axes[0].set_ylim(0, max(fp) * 1.25 + 1)
    axes[1].set_ylim(0, 1.05)
    fig.suptitle("False-Positive Suppression and Instance Precision (Val)",
                 fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(chart_dir / "chart2_fp_reduction.png",
                dpi=300, facecolor="white")
    plt.close(fig)

    # chart 3: per-frame foreground Dice
    frames = sorted({r["frame"] for r in results["val"]["per_frame"]})
    data = {m: [] for m in modes}
    for frame in frames:
        for m in modes:
            row = next(r for r in results["val"]["per_frame"]
                       if r["frame"] == frame and r["mode"] == m)
            data[m].append(row["fg_dice"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300,
                             gridspec_kw={"width_ratios": [2, 1]})
    xs = np.arange(len(frames))
    for m, label, color in zip(modes, labels, colors):
        axes[0].plot(xs, data[m], marker="o", linewidth=2, markersize=5,
                     label=label, color=color)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([f[-2:] for f in frames], fontsize=9)
    axes[0].set_xlabel("Val frame", fontsize=11)
    axes[0].set_ylabel("Foreground Mean Dice", fontsize=11)
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=10)
    axes[0].set_title("Per-Frame Performance", fontsize=13, weight="bold")
    axes[1].boxplot([data[m] for m in modes], tick_labels=labels,
                    showmeans=True)
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].tick_params(axis="x", labelsize=9, rotation=15)
    axes[1].set_title("Distribution over 8 Frames", fontsize=13, weight="bold")
    fig.suptitle("Validation Stability of Single-Modality vs Fusion",
                 fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(chart_dir / "chart3_per_frame_stability.png",
                dpi=300, facecolor="white")
    plt.close(fig)


def write_metrics(results, out_dir: Path, cfg):
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(results["checkpoint"]),
        "seed": results["seed"],
        "postprocess": {
            "defect_conf_thresh": CONF_THRESH,
            "min_area_by_class": MIN_AREA_BY_CLASS,
            "min_defect_area": MIN_AREA_FALLBACK,
            "morphology": "disabled",
        },
        "splits": {k: v for k, v in results.items()
                   if k in ("val", "test")},
    }
    (metrics_dir / "ablation_summary.json").write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows = []
    for split in ("val", "test"):
        for mode in MODES:
            v = results[split]["modes"][mode]
            pc = {c["class"]: c for c in v["pixel"]["per_class"]}
            i2 = v["instance"]["2"]
            i4 = v["instance"]["4"]
            ic = v["instance_combined"]
            rows.append({
                "split": split,
                "mode": MODE_LABEL[mode],
                "fg_mean_dice": v["pixel"]["macro_fg"]["dice"],
                "fg_miou": v["pixel"]["macro_fg"]["iou"],
                "bead_iou": pc[1]["iou"],
                "bead_precision": pc[1]["precision"],
                "bead_recall": pc[1]["recall"],
                "depression_iou": pc[2]["iou"],
                "depression_precision": pc[2]["precision"],
                "depression_recall": pc[2]["recall"],
                "lof_iou": pc[4]["iou"],
                "lof_precision": pc[4]["precision"],
                "lof_recall": pc[4]["recall"],
                "dep_instance_recall": i2["recall"],
                "dep_instance_precision": i2["precision"],
                "lof_instance_recall": i4["recall"],
                "lof_instance_precision": i4["precision"],
                "defect_instance_recall": ic["recall"],
                "defect_instance_precision": ic["precision"],
                "fp_per_frame": ic["fp_per_frame"],
                "n_frames": results[split]["n_frames"],
            })
    keys = list(rows[0].keys())
    with (metrics_dir / "ablation_table.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    # per-frame csv
    pf = results["val"]["per_frame"]
    with (metrics_dir / "per_frame_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(pf[0].keys()))
        writer.writeheader()
        writer.writerows(pf)
    return rows


def main():
    cli = build_parser().parse_args()
    device = torch.device(cli.device)
    out_dir = Path(cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "charts").mkdir(parents=True, exist_ok=True)
    (out_dir / "visuals_full").mkdir(parents=True, exist_ok=True)
    (out_dir / "visuals_zoom").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)

    cfg = load_classes("configs/classes.yaml")
    ckpt = torch.load(cli.checkpoint, map_location="cpu")
    model_args = _fill_model_args(argparse.Namespace(**ckpt.get("args", {})))
    model_args.device = cli.device
    if cli.num_samples is None:
        cli.num_samples = int(getattr(model_args, "num_samples", 4))
    if int(model_args.num_classes) != cfg.num_classes:
        print(f"[warn] ckpt num_classes={model_args.num_classes}, "
              f"classes={cfg.num_classes}")

    from dataset.native_dataset import NativePatchDataset as _NPD
    ds0 = _NPD(
        root=cli.val_root, split=cli.val_split,
        patch_size=int(model_args.patch_size),
        roi_dilate=int(model_args.roi_dilate),
        max_tokens=int(model_args.max_tokens),
        max_points=int(model_args.max_points),
        require_label=True, seed=int(cli.seed),
        roi_mode=str(model_args.roi_mode),
        roi_class=int(model_args.roi_class),
        point_include_background=bool(model_args.point_include_background),
        augment=False,
    )
    meta = ds0._read_meta(ds0.samples[0])
    extractor, adapter, fusion, _ = T.build_components_native(
        model_args, device, meta
    )
    T.load_checkpoint(cli.checkpoint, extractor, fusion, adapter)
    extractor.eval(); adapter.eval(); fusion.eval()
    torch.manual_seed(int(cli.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(cli.seed))

    val = run_split("val", cli.val_root, cli.val_split, model_args, cfg,
                    extractor, adapter, fusion, device, cli)
    test = run_split("test", cli.test_root, cli.test_split, model_args, cfg,
                     extractor, adapter, fusion, device, cli)
    results = {
        "checkpoint": cli.checkpoint, "seed": cli.seed,
        "val": val, "test": test,
    }
    rows = write_metrics(results, out_dir, cfg)
    make_visuals(results, cfg, out_dir, cli.val_root, cli.test_root, cli.seed)
    make_charts(results, out_dir)
    print(json.dumps(_jsonable(rows), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()