"""Zero-out branch ablation for a trained OQ-PF checkpoint (inference only).

Variants
    normal        trained model
    zero_P_I      image-private stream (P_I) disabled
    zero_hr_img   high-res image -> point head path disabled
    zero_geom     explicit local geometry disabled
    zero_F_P      gPoE fused-token residual in the point head disabled

Reports fg image/point mIoU and per-class IoU (class ids 0..C-1) on the val
split, saving everything as JSON.

Example::

    python utils/branch_ablation.py \
        --checkpoint checkpoints/oqpf_v8_nopointpriv_archive/seed0/best.pt \
        --out /root/branch_ablation/seed0.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "utils"))

import train as T
import model_utils as MU
from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes


class Zeroable(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.zero = False

    def forward(self, x, *args, **kwargs):
        out = self.module(x, *args, **kwargs)
        return out * 0.0 if self.zero else out


@torch.no_grad()
def collect_canvases(args, device, extractor, adapter, fusion, val_loader):
    c = args.num_classes
    p = int(getattr(args, "patch_size", 8))
    canvases = {}
    cm_pt = torch.zeros(c, c, dtype=torch.float64)
    limit = int(getattr(args, "limit_batches", 0) or 0)
    for step, raw in enumerate(val_loader):
        if limit and step >= limit:
            break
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
        rh = min(bh * p, tgt.shape[0])
        rw = min(bw * p, tgt.shape[1])
        tcrop = tgt[:rh, :rw]
        pcrop = pred[:rh, :rw]
        valid = tcrop != 255
        ys, xs = y0 * p, x0 * p
        pc[ys:ys + rh, xs:xs + rw][valid] = pcrop[valid]
        gc[ys:ys + rh, xs:xs + rw][valid] = tcrop[valid]
        vc[ys:ys + rh, xs:xs + rw] |= valid
        for logits, tgt_p, mask in zip(
            out["pt_logits"], batch["point_labels"], batch["point_valid"]
        ):
            if logits.shape[1] == 0:
                continue
            pp = logits[0].argmax(-1).cpu()
            cm_pt += T.confusion(pp, tgt_p.cpu(), c, valid=mask.cpu())
    return canvases, cm_pt


def metrics(canvases, cm_pt, c):
    cm_img = torch.zeros(c, c, dtype=torch.float64)
    for pc, gc, vc in canvases.values():
        cm_img += T.confusion(
            torch.from_numpy(pc), torch.from_numpy(gc), c,
            valid=torch.from_numpy(vc),
        )
    img_fg, _ = T.miou_f1(cm_img, ignore_background=True)
    pt_fg, _ = T.miou_f1(cm_pt, ignore_background=True)

    def per_class(cm):
        tp = cm.diag()
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        iou = tp / (tp + fp + fn).clamp_min(1.0)
        present = (cm.sum(1) > 0).tolist()
        return [float(v) for v in iou], [bool(v) for v in present]

    img_iou, img_present = per_class(cm_img)
    pt_iou, pt_present = per_class(cm_pt)
    return {
        "fg_img_miou": float(img_fg),
        "fg_pt_miou": float(pt_fg),
        "fg_miou": 0.5 * (float(img_fg) + float(pt_fg)),
        "img_iou": img_iou,
        "pt_iou": pt_iou,
        "present": [a or b for a, b in zip(img_present, pt_present)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "datasets/waam_official"))
    ap.add_argument("--classes", default=str(CLASSES_PATH))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-val", default=0, type=int)
    ap.add_argument("--out", default="")
    cli = ap.parse_args()

    cfg = load_classes(cli.classes)
    args, _ = MU.build_args(SimpleNamespace(
        checkpoint=cli.checkpoint, data_root=cli.data_root,
        classes=cli.classes, device=cli.device,
    ))
    args.limit_batches = cli.limit_val
    device = torch.device(
        cli.device if torch.cuda.is_available() or cli.device == "cpu" else "cpu"
    )
    extractor, adapter, fusion, criterion, train_loader, val_loader = \
        MU.build_model(args, device)
    extractor.eval(); adapter.eval(); fusion.eval()

    fusion.private_rgb = Zeroable(fusion.private_rgb)
    fusion.img_to_pt = Zeroable(fusion.img_to_pt)
    fusion.pt_geom_proj = Zeroable(fusion.pt_geom_proj)
    fusion.pt_fused_norm = Zeroable(fusion.pt_fused_norm)
    targets = {
        "zero_P_I": fusion.private_rgb,
        "zero_hr_img": fusion.img_to_pt,
        "zero_geom": fusion.pt_geom_proj,
        "zero_F_P": fusion.pt_fused_norm,
    }

    results = {}
    for variant in ("normal", "zero_P_I", "zero_hr_img", "zero_geom", "zero_F_P"):
        for mod in targets.values():
            mod.zero = False
        if variant != "normal":
            targets[variant].zero = True
        canvases, cm_pt = collect_canvases(
            args, device, extractor, adapter, fusion, val_loader
        )
        r = metrics(canvases, cm_pt, args.num_classes)
        results[variant] = r
        print(f"[{variant}] fg={r['fg_miou']:.4f} "
              f"(img={r['fg_img_miou']:.4f}, pt={r['fg_pt_miou']:.4f})",
              flush=True)

    payload = {
        "checkpoint": str(cli.checkpoint),
        "classes": [cfg.name_of(i) for i in range(cfg.num_classes)],
        "val_split": args.val_split,
        "results": results,
    }
    if cli.out:
        Path(cli.out).parent.mkdir(parents=True, exist_ok=True)
        Path(cli.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        print(f"[saved] {cli.out}", flush=True)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
