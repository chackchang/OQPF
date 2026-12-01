"""Multi-seed paper statistics for locked OQ-PF checkpoints.

Loads ``<root>/seed*/best.pt``, evaluates each on the val split, and reports
mean ± std for:

* fg_miou / fg_img_miou / fg_pt_miou
* frame_mean_miou / frame_img_f1 / frame_pt_f1
* per-class image and point IoU (class ids 0..C-1)

Example::

    python utils/paper_stats.py \
        --root checkpoints/oqpf_v8_nopointpriv_archive \
        --out checkpoints/oqpf_v8_paper_summary/b_main.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "utils"))
sys.path.insert(0, str(ROOT / "utils" / "paper_analysis"))

import train as T
import model_utils as MU
import branch_ablation as BA
from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes


def evaluate_ckpt(path, data_root, classes, device):
    args, _ = MU.build_args(SimpleNamespace(
        checkpoint=str(path), data_root=str(data_root), classes=str(classes),
        device=str(device),
    ))
    args.limit_batches = 0
    extractor, adapter, fusion, criterion, train_loader, val_loader = \
        MU.build_model(args, device)
    canvases, cm_pt = BA.collect_canvases(
        args, device, extractor, adapter, fusion, val_loader
    )
    c = args.num_classes
    cm_img = torch.zeros(c, c, dtype=torch.float64)
    for pc, gc, vc in canvases.values():
        cm_img += T.confusion(
            torch.from_numpy(pc), torch.from_numpy(gc), c,
            valid=torch.from_numpy(vc),
        )
    img_miou, img_f1 = T.miou_f1(cm_img)
    pt_miou, pt_f1 = T.miou_f1(cm_pt)
    fg_img, _ = T.miou_f1(cm_img, ignore_background=True)
    fg_pt, _ = T.miou_f1(cm_pt, ignore_background=True)

    def per_class(cm):
        tp = cm.diag(); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
        iou = tp / (tp + fp + fn).clamp_min(1.0)
        present = (cm.sum(1) > 0).tolist()
        return [float(x) for x in iou], [bool(x) for x in present]

    img_iou, img_present = per_class(cm_img)
    pt_iou, pt_present = per_class(cm_pt)

    def macc(cm):
        tp = cm.diag()
        recall = tp / (cm.sum(1)).clamp_min(1.0)
        present = (cm.sum(1) > 0).clone()
        present[0] = False
        return float(recall[present].mean()) if bool(present.any()) else 0.0

    return {
        "checkpoint": str(path),
        "fg_miou": 0.5 * (fg_img + fg_pt),
        "fg_img_miou": fg_img, "fg_pt_miou": fg_pt,
        "frame_mean_miou": 0.5 * (img_miou + pt_miou),
        "frame_img_miou": img_miou, "frame_pt_miou": pt_miou,
        "frame_img_f1": img_f1, "frame_pt_f1": pt_f1,
        "pt_macc": macc(cm_pt),
        "img_iou": img_iou, "pt_iou": pt_iou,
        "present": [a or b for a, b in zip(img_present, pt_present)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="directory containing seed*/best.pt")
    ap.add_argument("--data-root", default=str(ROOT / "datasets/waam_official"))
    ap.add_argument("--classes", default=str(CLASSES_PATH))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    cli = ap.parse_args()

    cfg = load_classes(cli.classes)
    device = torch.device(
        cli.device if torch.cuda.is_available() or cli.device == "cpu" else "cpu"
    )
    root = Path(cli.root)
    ckpts = sorted(root.glob("seed*/best.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no seed*/best.pt under {root}")
    per_seed = {}
    for ck in ckpts:
        seed = ck.parent.name
        r = evaluate_ckpt(ck, cli.data_root, cli.classes, device)
        per_seed[seed] = r
        print(f"[{seed}] fg={r['fg_miou']:.4f} "
              f"(img={r['fg_img_miou']:.4f}, pt={r['fg_pt_miou']:.4f})",
              flush=True)

    scalars = ("fg_miou", "fg_img_miou", "fg_pt_miou", "frame_mean_miou",
               "frame_img_f1", "frame_pt_f1", "pt_macc")
    summary = {}
    for k in scalars:
        vals = [per_seed[s][k] for s in per_seed]
        summary[k] = {
            "mean": statistics.mean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "values": vals,
        }
    c = cfg.num_classes
    names = [cfg.name_of(i) for i in range(c)]
    for space in ("img_iou", "pt_iou"):
        summary[space] = {}
        for i, name in enumerate(names):
            vals = [per_seed[s][space][i] for s in per_seed]
            summary[space][name] = {
                "mean": statistics.mean(vals),
                "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                "values": vals,
            }
    payload = {
        "root": str(root),
        "classes": names,
        "seeds": list(per_seed),
        "per_seed": per_seed,
        "summary": summary,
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
