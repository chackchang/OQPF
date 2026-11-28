"""Create a qualitative mid-vs-hybrid validation inference comparison sheet."""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "utils"))
sys.path.insert(0, str(ROOT / "scripts"))

import badcase_report as BR
import model_utils as MU
from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes


def collect(checkpoint: str, data_root: str, split: str, device: str):
    args, _ = MU.build_args(SimpleNamespace(
        checkpoint=checkpoint, data_root=data_root,
        classes=str(CLASSES_PATH), device=device,
    ))
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    extractor, adapter, fusion, _, _, val_loader = MU.build_model(args, dev)
    canvases = BR.collect_with_targets(
        args, dev, extractor, adapter, fusion, val_loader
    )
    del extractor, adapter, fusion, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return canvases


def crop_box(rgb, gt, preds, margin=80):
    fg = gt > 0
    for p in preds:
        fg |= p > 0
    if not fg.any():
        return 0, 0, rgb.shape[1], rgb.shape[0]
    ys, xs = np.nonzero(fg)
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(rgb.shape[0], int(ys.max()) + 1 + margin)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(rgb.shape[1], int(xs.max()) + 1 + margin)
    return y0, y1, x0, x1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "datasets/waam_official_dy"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--baseline", default=str(ROOT / "checkpoints/oqpf_labelme_dy/baseline/best.pt"))
    ap.add_argument("--mid", default=str(ROOT / "checkpoints/oqpf_labelme_dy/mid/best.pt"))
    ap.add_argument("--hybrid-v2", dest="hybrid_v2",
                    default=str(ROOT / "checkpoints/oqpf_labelme_dy/hybrid_v2/best.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    cli = ap.parse_args()

    cfg = load_classes(str(CLASSES_PATH))
    lut = cfg.color_lut()
    base = collect(cli.baseline, cli.data_root, cli.split, cli.device)
    mid = collect(cli.mid, cli.data_root, cli.split, cli.device)
    hyb = collect(cli.hybrid_v2, cli.data_root, cli.split, cli.device)

    rows = []
    for frame in sorted(mid):
        pb, gb, _ = base[frame]
        pm, gm, _ = mid[frame]
        ph, gh, _ = hyb[frame]
        d = Path(cli.data_root) / cli.split / frame
        rgb = np.asarray(Image.open(d / "rgb.png").convert("RGB"))
        gt = np.asarray(Image.open(d / "label.png").convert("L"))
        y0, y1, x0, x1 = crop_box(rgb, gt, [pb, pm, ph])
        crop = (slice(y0, y1), slice(x0, x1))
        pred_b = lut[pb[crop]]
        pred_m = lut[pm[crop]]
        pred_h = lut[ph[crop]]
        overlay = (
            rgb[crop].astype(np.float32) * 0.5
            + pred_m.astype(np.float32) * 0.5
        ).clip(0, 255).astype(np.uint8)
        panels = [
            BR.panel(rgb[crop], f"{frame}  RGB"),
            BR.panel(lut[gt[crop]], "GT"),
            BR.panel(pred_b, "Baseline prediction"),
            BR.panel(pred_m, "Mid prediction"),
            BR.panel(pred_h, "Hybrid-v2 prediction"),
            BR.panel(overlay, "Mid overlay"),
        ]
        gap = Image.new("RGB", (10, panels[0].height), "white")
        row = Image.new(
            "RGB",
            (sum(p.width for p in panels) + 10 * (len(panels) - 1),
             panels[0].height),
            "white",
        )
        x = 0
        for i, p in enumerate(panels):
            row.paste(p, (x, 0)); x += p.width
            if i < len(panels) - 1:
                row.paste(gap, (x, 0)); x += gap.width
        rows.append(row)
        print(f"[row] {frame}", flush=True)

    sheet = Image.new(
        "RGB", (rows[0].width, sum(r.height + 10 for r in rows)), "white"
    )
    y = 0
    for row in rows:
        sheet.paste(row, (0, y)); y += row.height + 10
    out = Path(cli.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, dpi=(200, 200))
    print(f"[saved] {out} {sheet.size}", flush=True)


if __name__ == "__main__":
    main()
