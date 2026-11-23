"""Turn a raw v8 inference label map into previews and per-frame metrics.

The inference script writes one label PNG per frame.  This tool adds:

    pred_v8.png              morphology-cleaned label map
    pred_v8_color.png        class colours
    pred_v8_overlay.png      RGB + prediction
    pred_v8_preview.png      RGB | GT | prediction | overlay (full frame)
    pred_v8_roi_zoom.png     same four panels, cropped around the GT ROI
    metrics.json             per-class P/R/IoU + foreground binary metrics

Example::

    python scripts/visualize_infer_output.py \
        --sample-dir datasets/waam_official/train/frame_0001 \
        --pred checkpoints/oqpf_v8/vis_frame_0001/pred_v8_raw.png \
        --out-dir checkpoints/oqpf_v8/vis_frame_0001
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Visualise inference output")
    p.add_argument("--sample-dir", required=True)
    p.add_argument("--pred", required=True,
                   help="raw prediction label PNG from scripts/infer.py")
    p.add_argument("--out-dir", default="")
    p.add_argument("--classes", default=str(CLASSES_PATH))
    p.add_argument("--morph-kernel", default=9, type=int)
    p.add_argument("--morph-iterations", default=1, type=int)
    p.add_argument("--morph-classes", nargs="+", type=int, default=[2])
    p.add_argument("--alpha", default=0.5, type=float)
    p.add_argument("--display-width", default=1000, type=int)
    p.add_argument("--crop-margin", default=80, type=int)
    p.add_argument("--raw-name", default="pred_v8_raw.png")
    p.add_argument("--name", default="pred_v8")
    return p


def postprocess(canvas: np.ndarray, class_ids, kernel_size: int,
                iterations: int) -> np.ndarray:
    if kernel_size <= 0 or not class_ids:
        return canvas
    import cv2

    out = canvas.copy()
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (int(kernel_size), int(kernel_size))
    )
    for cid in class_ids:
        mask = (canvas == int(cid)).astype(np.uint8)
        closed = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel, iterations=int(iterations)
        )
        out[closed > 0] = int(cid)
    return out


def down(image: np.ndarray, width: int) -> np.ndarray:
    if width <= 0 or image.shape[1] <= width:
        return image
    h = max(1, round(image.shape[0] * width / image.shape[1]))
    mode = Image.BILINEAR if image.ndim == 3 else Image.NEAREST
    return np.asarray(Image.fromarray(image).resize((width, h), mode))


def panel_row(panels: list[np.ndarray]) -> np.ndarray:
    h = max(p.shape[0] for p in panels)
    sep = np.full((h, 8, 3), 255, dtype=np.uint8)
    parts = []
    for i, p in enumerate(panels):
        if i:
            parts.append(sep)
        parts.append(p)
    return np.concatenate(parts, axis=1)


def up(image: np.ndarray, scale: int = 2) -> np.ndarray:
    h, w = image.shape[:2]
    mode = Image.BICUBIC if image.ndim == 3 else Image.NEAREST
    return np.asarray(Image.fromarray(image).resize((w * scale, h * scale), mode))


def prf(cm: np.ndarray) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    prec = tp / np.clip(tp + fp, 1.0, None)
    rec = tp / np.clip(tp + fn, 1.0, None)
    iou = tp / np.clip(tp + fp + fn, 1.0, None)
    support = cm.sum(1)
    present = support > 0
    f1 = 2 * tp / np.clip(2 * tp + fp + fn, 1.0, None)
    return {
        "tp": tp, "fp": fp, "fn": fn, "support": support,
        "precision": prec, "recall": rec, "iou": iou, "f1": f1,
        "present": present,
    }


def binary_fg(pred: np.ndarray, target: np.ndarray) -> dict:
    p = pred > 0
    t = target > 0
    tp = int(np.sum(p & t))
    fp = int(np.sum(p & ~t))
    fn = int(np.sum(~p & t))
    tn = int(np.sum(~p & ~t))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
    }


def main() -> None:
    args = build_parser().parse_args()
    sample = Path(args.sample_dir)
    out = Path(args.out_dir) if args.out_dir else Path(args.pred).parent
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_classes(args.classes)
    n_cls = cfg.num_classes
    lut = cfg.color_lut()

    rgb = np.asarray(Image.open(sample / "rgb.png").convert("RGB"))
    gt_path = sample / "label.png"
    gt = (
        np.asarray(Image.open(gt_path).convert("L"))
        if gt_path.is_file() else np.zeros(rgb.shape[:2], dtype=np.uint8)
    )
    raw = np.asarray(Image.open(args.pred).convert("L"))
    if raw.shape != gt.shape:
        raise ValueError(f"pred shape {raw.shape} != GT shape {gt.shape}")
    pred = postprocess(
        raw, args.morph_classes, args.morph_kernel, args.morph_iterations
    )
    raw_path = out / args.raw_name
    if raw_path.resolve() != Path(args.pred).resolve():
        Image.fromarray(raw, mode="L").save(raw_path)

    color = lut[pred]
    overlay = (
        rgb.astype(np.float32) * (1.0 - args.alpha)
        + color.astype(np.float32) * args.alpha
    ).clip(0, 255).astype(np.uint8)
    Image.fromarray(pred, mode="L").save(out / f"{args.name}.png")
    Image.fromarray(color).save(out / f"{args.name}_color.png")
    Image.fromarray(overlay).save(out / f"{args.name}_overlay.png")

    panels = [
        down(rgb, args.display_width),
        down(lut[gt], args.display_width),
        down(color, args.display_width),
        down(overlay, args.display_width),
    ]
    Image.fromarray(panel_row(panels)).save(
        out / f"{args.name}_preview.png"
    )

    fg = gt > 0
    if fg.any():
        ys, xs = np.nonzero(fg)
        m = int(args.crop_margin)
        y0 = max(0, int(ys.min()) - m)
        y1 = min(gt.shape[0], int(ys.max()) + 1 + m)
        x0 = max(0, int(xs.min()) - m)
        x1 = min(gt.shape[1], int(xs.max()) + 1 + m)
    else:
        ys, xs = np.nonzero(pred > 0)
        if len(ys):
            y0, y1 = max(0, int(ys.min()) - 80), int(ys.max()) + 81
            x0, x1 = max(0, int(xs.min()) - 80), int(xs.max()) + 81
        else:
            y0, x0, y1, x1 = 0, 0, gt.shape[0], gt.shape[1]
    crop = (slice(y0, y1), slice(x0, x1))
    zoom = [
        up(rgb[crop]),
        up(lut[gt[crop]]),
        up(color[crop]),
        up(overlay[crop]),
    ]
    Image.fromarray(panel_row(zoom)).save(
        out / f"{args.name}_roi_zoom.png"
    )

    def metrics_for(label_map: np.ndarray) -> dict:
        keep = (gt >= 0) & (gt < n_cls) & (label_map >= 0) & (label_map < n_cls)
        cm = np.bincount(
            gt[keep].astype(np.int64) * n_cls
            + label_map[keep].astype(np.int64),
            minlength=n_cls * n_cls,
        ).reshape(n_cls, n_cls)
        stats = prf(cm)
        present = stats["present"]
        per_class = []
        for c in range(n_cls):
            per_class.append({
                "class": c,
                "name": cfg.name_of(c),
                "support": int(stats["support"][c]),
                "predicted": int((label_map == c).sum()),
                "precision": float(stats["precision"][c]),
                "recall": float(stats["recall"][c]),
                "iou": float(stats["iou"][c]),
                "f1": float(stats["f1"][c]),
            })
        return {
            "macro_precision": float(stats["precision"][present].mean())
            if present.any() else 0.0,
            "macro_recall": float(stats["recall"][present].mean())
            if present.any() else 0.0,
            "macro_iou": float(stats["iou"][present].mean())
            if present.any() else 0.0,
            "macro_f1": float(stats["f1"][present].mean())
            if present.any() else 0.0,
            "per_class": per_class,
        }

    result = {
        "frame": sample.name,
        "all_pixel": metrics_for(pred),
        "raw": metrics_for(raw),
        "foreground_binary": binary_fg(pred, gt),
        "foreground_binary_raw": binary_fg(raw, gt),
        "crop_box": [int(y0), int(x0), int(y1), int(x1)],
    }
    (out / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[vis] {sample.name}: macro IoU={result['all_pixel']['macro_iou']:.4f}, "
        f"raw={result['raw']['macro_iou']:.4f}, "
        f"fg IoU={result['foreground_binary']['iou']:.4f}"
    )
    print("[vis] saved", out)


if __name__ == "__main__":
    main()
