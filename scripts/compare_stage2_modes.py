"""Compare per-instance and union stage-2 label maps (IoU / agreement)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.classes import load_classes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=str(
        ROOT / "vis_yolo_test" / "stage2_pred.png"))
    ap.add_argument("--b", default=str(
        ROOT / "vis_yolo_test" / "stage2_union_pred.png"))
    ap.add_argument(
        "--image",
        default=str(ROOT / "data" / "第二块" / "20" /
                    "2026-11-13-13-50-13_SaveImage.png"),
    )
    ap.add_argument("--out-dir", default=str(ROOT / "vis_yolo_test"))
    ap.add_argument("--metrics-a", default=str(
        ROOT / "vis_yolo_test" / "stage2_exe_result.json"))
    ap.add_argument("--metrics-b", default=str(
        ROOT / "vis_yolo_test" / "stage2_union_exe_result.json"))
    ap.add_argument("--classes", default=str(ROOT / "configs" / "classes.yaml"))
    ap.add_argument("--name", default="stage2_union_vs_per_instance")
    args = ap.parse_args()

    cfg = load_classes(args.classes)
    a = np.asarray(Image.open(args.a).convert("L"))
    b = np.asarray(Image.open(args.b).convert("L"))
    if a.shape != b.shape:
        raise ValueError(f"label shapes differ: {a.shape} vs {b.shape}")

    per_class = {}
    for c in range(cfg.num_classes):
        ma = a == c
        mb = b == c
        inter = int(np.logical_and(ma, mb).sum())
        union = int(np.logical_or(ma, mb).sum())
        denom = max(int(ma.sum()), int(mb.sum()), 1)
        per_class[cfg.name_of(c)] = {
            "iou": float(inter / union) if union else 0.0,
            "agreement": float(inter / denom),
            "intersection_px": inter,
            "union_px": union,
            "mode_a_px": int(ma.sum()),
            "mode_b_px": int(mb.sum()),
        }

    overall = float((a == b).mean())
    fg_union = np.logical_or(a > 0, b > 0)
    fg_both = np.logical_and(a > 0, b > 0)
    fg_agreement = float(fg_both.sum() / max(int(fg_union.sum()), 1))
    da = a >= 2
    db = b >= 2
    d_union = np.logical_or(da, db)
    defect_iou = float(
        np.logical_and(da, db).sum() / max(int(d_union.sum()), 1)
    )

    exe_a = json.loads(Path(args.metrics_a).read_text(encoding="utf-8")) \
        if Path(args.metrics_a).is_file() else {}
    exe_b = json.loads(Path(args.metrics_b).read_text(encoding="utf-8")) \
        if Path(args.metrics_b).is_file() else {}
    metrics = {
        "per_instance": str(args.a),
        "union": str(args.b),
        "overall_pixel_agreement": overall,
        "foreground_agreement": fg_agreement,
        "bead_iou": per_class[cfg.name_of(1)]["iou"],
        "defect_binary_iou": defect_iou,
        "per_class": per_class,
        "cost_ms_a": exe_a.get("cost_ms"),
        "cost_ms_b": exe_b.get("cost_ms"),
        "rois_a": exe_a.get("rois_count"),
        "rois_b": exe_b.get("rois_count"),
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    lut = cfg.color_lut()
    diff = a != b
    diff_vis = (rgb.astype(np.float32) * 0.30).astype(np.uint8)
    diff_vis[diff] = np.array([255, 40, 40], dtype=np.uint8)
    panels = [rgb, lut[a], lut[b], diff_vis]
    imgs = []
    for panel in panels:
        im = Image.fromarray(panel)
        imgs.append(im.resize(
            (1000, max(1, round(panel.shape[0] * 1000 / panel.shape[1]))),
            Image.BICUBIC,
        ))
    sep = Image.new("RGB", (8, imgs[0].height), "white")
    compare = Image.new(
        "RGB", (sum(p.width for p in imgs) + 3 * sep.width, imgs[0].height),
        "white",
    )
    x = 0
    for i, im in enumerate(imgs):
        if i:
            compare.paste(sep, (x, 0)); x += sep.width
        compare.paste(im, (x, 0)); x += im.width
    compare.save(out / f"{args.name}_compare.png")


if __name__ == "__main__":
    main()