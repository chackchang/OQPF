"""Per-frame / per-class error breakdown and GT-vs-pred visualization.

Evaluates one checkpoint on the val split, prints a per-frame per-class IoU
table (image and point), saves the same numbers as JSON, and writes RGB | GT |
Pred side-by-side PNGs (plus a contact sheet) for visual error inspection.

Example::

    python utils/badcase_report.py \
        --checkpoint checkpoints/oqpf_v8_sharedaux_archive/seed1024/best.pt \
        --out-dir checkpoints/oqpf_v8_sharedaux_archive/vis_val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "utils"))

import train as T
import model_utils as MU
from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes

ASCII = {
    "背景": "bg", "焊道": "bead", "凹陷": "depression",
    "飞溅": "spatter", "未熔合": "lack-of-fusion",
}


def ascii_name(cfg, cid):
    name = cfg.name_of(cid)
    return ASCII.get(name, name)


def build(cli):
    args, ckpt = MU.build_args(cli)
    device = torch.device(
        cli.device if torch.cuda.is_available() or cli.device == "cpu" else "cpu"
    )
    extractor, adapter, fusion, criterion, train_loader, val_loader = \
        MU.build_model(args, device)
    return args, device, extractor, adapter, fusion, val_loader


def iou_per_class(cm):
    cm = cm.double()
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    present = cm.sum(1) > 0
    iou = (tp / (tp + fp + fn).clamp_min(1.0)).numpy()
    return iou, present.numpy()


@torch.no_grad()
def collect_with_targets(args, device, extractor, adapter, fusion, val_loader):
    c = args.num_classes
    p = int(getattr(args, "patch_size", 8))
    canvases = {}
    for raw in val_loader:
        batch = T.move_native(raw, device)
        out, _ = T.run_forward_native(
            batch, extractor, adapter, fusion, device, args, sample=False
        )
        pred = out["img_logits"][0].argmax(0).cpu().numpy()
        tgt = batch["roi_label"][0].cpu().numpy()
        box = out["roi_boxes"][0].cpu().numpy().astype(int)
        frame = batch["frames"][0]
        h, w = int(batch["heights"][0]), int(batch["widths"][0])
        if frame not in canvases:
            canvases[frame] = [
                np.zeros((h, w), np.uint8),
                np.zeros((h, w), np.uint8),
                np.zeros((h, w), bool),
            ]
        pc, gc, vc = canvases[frame]
        y0, x0, bh, bw = [int(v) for v in box]
        rh, rw = bh * p, bw * p
        rh = min(rh, tgt.shape[0])
        rw = min(rw, tgt.shape[1])
        tcrop = tgt[:rh, :rw]
        pcrop = pred[:rh, :rw]
        valid = tcrop != 255
        ys, xs = y0 * p, x0 * p
        pc[ys:ys + rh, xs:xs + rw][valid] = pcrop[valid]
        gc[ys:ys + rh, xs:xs + rw][valid] = tcrop[valid]
        vc[ys:ys + rh, xs:xs + rw] |= valid
    return canvases


def panel(img, title, width=520):
    im = Image.fromarray(img)
    scale = width / im.width
    im = im.resize((width, max(1, int(im.height * scale))), Image.BICUBIC)
    canvas = Image.new("RGB", (width, im.height + 24), "white")
    ImageDraw.Draw(canvas).text((6, 5), title, fill="black",
                                font=ImageFont.load_default())
    canvas.paste(im, (0, 24))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "datasets/waam_official"))
    ap.add_argument("--classes", default=str(CLASSES_PATH))
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--margin", default=80, type=int)
    ap.add_argument("--out-dir", default="")
    cli = ap.parse_args()

    cfg = load_classes(cli.classes)
    args, ckpt = MU.build_args(SimpleNamespace(
        checkpoint=cli.checkpoint, data_root=cli.data_root,
        classes=cli.classes, device=cli.device,
    ))
    args.limit_batches = 0
    device = torch.device(
        cli.device if torch.cuda.is_available() or cli.device == "cpu" else "cpu"
    )
    extractor, adapter, fusion, criterion, train_loader, val_loader = \
        MU.build_model(args, device)

    canvases = collect_with_targets(
        args, device, extractor, adapter, fusion, val_loader
    )
    # point confusion per frame
    c = args.num_classes
    cm_pt = {}
    with torch.no_grad():
        for raw in val_loader:
            batch = T.move_native(raw, device)
            out, _ = T.run_forward_native(
                batch, extractor, adapter, fusion, device, args, sample=False
            )
            frame = batch["frames"][0]
            cm_pt.setdefault(frame, torch.zeros(c, c, dtype=torch.float64))
            for logits, tgt, mask in zip(
                out["pt_logits"], batch["point_labels"], batch["point_valid"]
            ):
                if logits.shape[1] == 0:
                    continue
                pp = logits[0].argmax(-1).cpu()
                cm_pt[frame] += T.confusion(pp, tgt.cpu(), c, valid=mask.cpu())

    names = [ascii_name(cfg, i) for i in range(c)]
    header = "frame      img_fg  pt_fg  " + "  ".join(f"{n:>11s}" for n in names)
    print(header)
    report = {}
    for frame in sorted(canvases):
        pc, gc, vc = canvases[frame]
        cm_i = T.confusion(
            torch.from_numpy(pc), torch.from_numpy(gc), c,
            valid=torch.from_numpy(vc),
        )
        cm_p = cm_pt.get(frame, torch.zeros(c, c, dtype=torch.float64))
        img_fg, _ = T.miou_f1(cm_i, ignore_background=True)
        pt_fg, _ = T.miou_f1(cm_p, ignore_background=True)
        iou_i, present_i = iou_per_class(cm_i)
        iou_p, present_p = iou_per_class(cm_p)
        cells = []
        for k in range(c):
            if present_i[k] or present_p[k]:
                cells.append(f"{iou_i[k]:.3f}/{iou_p[k]:.3f}")
            else:
                cells.append("   -/-    ")
        print(f"{frame:10s} {img_fg:6.4f} {pt_fg:6.4f}  " + "  ".join(cells))
        report[frame] = {
            "img_fg_miou": float(img_fg), "pt_fg_miou": float(pt_fg),
            "img_iou": {names[k]: float(iou_i[k]) for k in range(c)},
            "pt_iou": {names[k]: float(iou_p[k]) for k in range(c)},
            "present": {names[k]: bool(present_i[k] or present_p[k])
                        for k in range(c)},
        }
    print("\n(cells are img/pt IoU)")

    out_dir = Path(cli.out_dir) if cli.out_dir else (
        Path(cli.checkpoint).parent / "vis_val"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "badcase_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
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
        gt_rgb = lut[gt_full[crop]]
        pred_rgb = lut[pc[crop]]
        p1 = panel(rgb[crop], f"{frame}  RGB")
        p2 = panel(gt_rgb, "GT")
        p3 = panel(pred_rgb, "Pred")
        gap = Image.new("RGB", (8, p1.height), "white")
        row = Image.new("RGB", (p1.width * 3 + 16, p1.height), "white")
        x = 0
        for pnl in (p1, gap, p2, gap, p3):
            row.paste(pnl, (x, 0)); x += pnl.width
        row.save(out_dir / f"{frame}.png")
        rows.append(row)
        print(f"[vis] {out_dir / (frame + '.png')}")

    if rows:
        total_h = sum(r.height + 8 for r in rows)
        sheet = Image.new("RGB", (rows[0].width, total_h), "white")
        y = 0
        for r in rows:
            sheet.paste(r, (0, y)); y += r.height + 8
        sheet.save(out_dir / "val_contact_sheet.png")
        print(f"[vis] {out_dir / 'val_contact_sheet.png'}")


if __name__ == "__main__":
    main()
