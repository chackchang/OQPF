"""Render a RGB | GT | Pred | Overlay contact sheet for any data split.

Example (training frames)::

    python utils/split_vis_summary.py \
        --checkpoint checkpoints/oqpf_v8_nopointpriv_seed2026/best.pt \
        --split train \
        --out checkpoints/oqpf_v8_nopointpriv_archive/vis_val/vis_train_contact_sheet.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "utils" / "paper_analysis"))

import train as T
import model_utils as MU
import badcase_report as BR
from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes
from dataset.native_dataset import build_native_dataset, collate_native


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "datasets/waam_official"))
    ap.add_argument("--classes", default=str(CLASSES_PATH))
    ap.add_argument("--split", default="train")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--margin", default=80, type=int)
    ap.add_argument("--out", required=True)
    cli = ap.parse_args()

    cfg = load_classes(cli.classes)
    args, _ = MU.build_args(SimpleNamespace(
        checkpoint=cli.checkpoint, data_root=cli.data_root,
        classes=cli.classes, device=cli.device,
    ))
    args.limit_batches = 0
    device = torch.device(
        cli.device if torch.cuda.is_available() or cli.device == "cpu" else "cpu"
    )
    extractor, adapter, fusion, criterion, _, _ = MU.build_model(args, device)

    ds = build_native_dataset(
        cli.data_root, cli.split,
        patch_size=args.patch_size, roi_dilate=args.roi_dilate,
        max_tokens=args.max_tokens, max_points=args.max_points,
        require_label=True, seed=args.seed,
        roi_mode=args.roi_mode, roi_class=args.roi_class,
        point_include_background=args.point_include_background,
    )
    loader = DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=collate_native, pin_memory=False,
    )
    canvases = BR.collect_with_targets(
        args, device, extractor, adapter, fusion, loader
    )

    lut = cfg.color_lut()
    rows = []
    for frame in sorted(canvases):
        pc, gc, vc = canvases[frame]
        sample_dir = Path(cli.data_root) / cli.split / frame
        rgb = np.asarray(Image.open(sample_dir / "rgb.png").convert("RGB"))
        gt_full = np.asarray(Image.open(sample_dir / "label.png").convert("L"))
        fg = (gc > 0) | (pc > 0)
        if fg.any():
            ys, xs = np.nonzero(fg)
            m = int(cli.margin)
            y0 = max(0, int(ys.min()) - m); y1 = min(rgb.shape[0], int(ys.max()) + 1 + m)
            x0 = max(0, int(xs.min()) - m); x1 = min(rgb.shape[1], int(xs.max()) + 1 + m)
        else:
            y0, x0, y1, x1 = 0, 0, rgb.shape[0], rgb.shape[1]
        crop = (slice(y0, y1), slice(x0, x1))
        pred_rgb = lut[pc[crop]]
        overlay = (
            rgb[crop].astype(np.float32) * 0.5
            + pred_rgb.astype(np.float32) * 0.5
        ).clip(0, 255).astype(np.uint8)
        panels = [
            BR.panel(rgb[crop], f"{frame}  RGB"),
            BR.panel(lut[gt_full[crop]], "GT"),
            BR.panel(pred_rgb, "Pred"),
            BR.panel(overlay, "Overlay"),
        ]
        gap = Image.new("RGB", (10, panels[0].height), "white")
        row = Image.new(
            "RGB", (sum(p.width for p in panels) + 10 * 3, panels[0].height), "white"
        )
        x = 0
        for i, p in enumerate(panels):
            row.paste(p, (x, 0)); x += p.width
            if i < len(panels) - 1:
                row.paste(gap, (x, 0)); x += gap.width
        rows.append(row)
        print(f"[row] {frame}", flush=True)

    total_h = sum(r.height + 10 for r in rows)
    sheet = Image.new("RGB", (rows[0].width, total_h), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height + 10
    out = Path(cli.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"[saved] {out} {sheet.size}", flush=True)


if __name__ == "__main__":
    main()
