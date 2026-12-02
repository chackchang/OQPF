"""Stage-2 final overlay and defect statistics from the deploy label map."""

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
    ap = argparse.ArgumentParser(description="Stage-2 deploy overlay")
    ap.add_argument("--pred", default=str(ROOT / "vis_yolo_test" / "stage2_pred.png"))
    ap.add_argument(
        "--image",
        default=str(ROOT / "data" / "第二块" / "20" /
                    "2026-11-13-13-50-13_SaveImage.png"),
    )
    ap.add_argument("--out-dir", default=str(ROOT / "vis_yolo_test"))
    ap.add_argument("--exe-json", default=str(
        ROOT / "vis_yolo_test" / "stage2_exe_result.json"))
    ap.add_argument("--classes", default=str(ROOT / "configs" / "classes.yaml"))
    ap.add_argument("--name", default="stage2_final")
    ap.add_argument("--width", default=1400, type=int)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_classes(args.classes)
    lut = cfg.color_lut()

    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    pred = np.asarray(Image.open(args.pred).convert("L"))
    if rgb.shape[:2] != pred.shape[:2]:
        raise ValueError(f"image {rgb.shape[:2]} != pred {pred.shape[:2]}")
    color = lut[pred]
    overlay = (
        rgb.astype(np.float32) * 0.55 + color.astype(np.float32) * 0.45
    ).clip(0, 255).astype(np.uint8)

    Image.fromarray(overlay).save(out_dir / f"{args.name}_overlay.png")
    preview = Image.fromarray(overlay)
    pw = args.width
    preview = preview.resize(
        (pw, max(1, round(overlay.shape[0] * pw / overlay.shape[1]))),
        Image.BICUBIC,
    )
    preview.save(out_dir / f"{args.name}_preview.png")

    panels = []
    for panel in (rgb, color, overlay):
        image = Image.fromarray(panel)
        panels.append(image.resize(
            (1000, max(1, round(panel.shape[0] * 1000 / panel.shape[1]))),
            Image.BICUBIC,
        ))
    sep = Image.new("RGB", (8, panels[0].height), "white")
    compare = Image.new(
        "RGB", (sum(p.width for p in panels) + 16, panels[0].height), "white"
    )
    x = 0
    for i, panel in enumerate(panels):
        if i:
            compare.paste(sep, (x, 0))
            x += sep.width
        compare.paste(panel, (x, 0))
        x += panel.width
    compare.save(out_dir / f"{args.name}_compare.png")

    counts = np.bincount(
        pred.reshape(-1).astype(np.int64), minlength=cfg.num_classes
    )
    per_class = {
        cfg.name_of(i): int(counts[i]) for i in range(cfg.num_classes)
    }
    defect_px = int(counts[2:].sum())
    total_fg = int(counts[1:].sum())
    metrics = {
        "pred": str(args.pred),
        "image": str(args.image),
        "height": int(pred.shape[0]),
        "width": int(pred.shape[1]),
        "class_pixel_counts": per_class,
        "bead_px": int(counts[1]),
        "defect_px": defect_px,
        "foreground_px": total_fg,
        "defect_ratio_of_foreground": (
            float(defect_px / total_fg) if total_fg else 0.0
        ),
    }
    exe_json = Path(args.exe_json)
    if exe_json.is_file():
        exe = json.loads(exe_json.read_text(encoding="utf-8"))
        metrics["deploy_exe"] = exe
    (out_dir / f"{args.name}_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()