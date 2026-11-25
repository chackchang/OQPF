"""Quick inference check: does the E2 ``pt_to_img`` branch help?

Runs the val split with the branch enabled (normal) and with the projected
point map zeroed, and reports overall and per-class IoU.

Example::

    python utils/zero_pt_to_img.py \
        --checkpoint checkpoints/oqpf_v8_e2_pt2img_seed0/best.pt \
        --out /root/e2_runs/zero_pt_to_img_seed0.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))

import contribution_analysis as CA
import branch_ablation as BA
from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "datasets/waam_official"))
    ap.add_argument("--classes", default=str(CLASSES_PATH))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    cli = ap.parse_args()

    cfg = load_classes(cli.classes)
    args, _ = CA.build_args(SimpleNamespace(
        checkpoint=cli.checkpoint, data_root=cli.data_root,
        classes=cli.classes, device=cli.device,
    ))
    args.limit_batches = 0
    device = torch.device(
        cli.device if torch.cuda.is_available() or cli.device == "cpu" else "cpu"
    )
    extractor, adapter, fusion, criterion, train_loader, val_loader = \
        CA.build_model(args, device)
    extractor.eval(); adapter.eval(); fusion.eval()
    if getattr(fusion, "pt_to_img", None) is None:
        raise RuntimeError("checkpoint has no pt_to_img branch")
    fusion.pt_to_img = BA.Zeroable(fusion.pt_to_img)

    results = {}
    for variant, zero in (("normal", False), ("zero_pt_to_img", True)):
        fusion.pt_to_img.zero = zero
        canvases, cm_pt = BA.collect_canvases(
            args, device, extractor, adapter, fusion, val_loader
        )
        r = BA.metrics(canvases, cm_pt, args.num_classes)
        results[variant] = r
        print(f"[{variant}] fg={r['fg_miou']:.4f} "
              f"(img={r['fg_img_miou']:.4f}, pt={r['fg_pt_miou']:.4f})",
              flush=True)

    payload = {
        "checkpoint": str(cli.checkpoint),
        "classes": [cfg.name_of(i) for i in range(cfg.num_classes)],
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
