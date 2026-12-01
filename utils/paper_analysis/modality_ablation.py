"""Unimodal / multimodal contribution ablation for a trained OQ-PF model.

Variants (val split, inference only)
    normal          full multimodal baseline
    rgb_only        gPoE precision T_P = 0 (h = mu_I), point backbone and
                    geometry disabled; the point head keeps only the high-res
                    image path
    pt_only         gPoE precision T_I = 0 (h = mu_P), image-private and the
                    high-res image -> point path disabled
    zero_shared_h   dec_rgb(h) and dec_pt(h) zeroed (shared stream removed)

Also reports the gPoE image/point precision share w_I / w_P on valid tokens
(mean, std, quantiles).

Example::

    python utils/modality_ablation.py \
        --checkpoint checkpoints/oqpf_v8_nopointpriv_archive/seed0/best.pt \
        --out /root/modality_ablation/seed0.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "utils"))

import train as T
import model_utils as MU
import branch_ablation as BA
from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes


class Zeroable(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.zero = False

    def forward(self, x, *args, **kwargs):
        out = self.module(x, *args, **kwargs)
        return out * 0.0 if self.zero else out


class VaePrecisionPatch(nn.Module):
    """Force one modality's posterior precision to zero (T = 1/varsigma)."""

    def __init__(self, vae):
        super().__init__()
        self.module = vae
        self.mode = None                     # None | "zero_T_I" | "zero_T_P"

    def forward(self, *args, **kwargs):
        out = self.module(*args, **kwargs)
        if self.mode == "zero_T_P":
            out["varsigma_P"] = torch.full_like(out["varsigma_P"], 1e9)
        elif self.mode == "zero_T_I":
            out["Sigma_I"] = torch.full_like(out["Sigma_I"], 1e9)
        return out


@torch.no_grad()
def fusion_weight_stats(args, device, extractor, adapter, fusion, loader,
                        limit=0):
    vals = []
    for step, raw in enumerate(loader):
        if limit and step >= limit:
            break
        batch = T.move_native(raw, device)
        out, _ = T.run_forward_native(
            batch, extractor, adapter, fusion, device, args, sample=False
        )
        num = out["alpha_I"] * out["T_I"]
        den = num + out["alpha_P"] * out["T_P"]
        wI = (num / den.clamp_min(1e-12)).mean(-1)       # [B,N]
        ctx = out["has_point_ctx"].bool()
        if bool(ctx.any()):
            vals.append(wI[ctx].cpu())
    if not vals:
        return {}
    w = torch.cat(vals).double()
    q = torch.quantile(
        w, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=torch.double)
    )
    return {
        "n_tokens": int(w.numel()),
        "w_I_mean": float(w.mean()),
        "w_I_std": float(w.std(unbiased=False)),
        "w_P_mean": float(1.0 - w.mean()),
        "w_I_quantiles": {
            "p10": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p90": float(q[4]),
        },
        "frac_tokens_img_majority": float((w > 0.5).double().mean()),
        "frac_tokens_pt_majority": float((w < 0.5).double().mean()),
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

    fusion.vae = VaePrecisionPatch(fusion.vae)
    fusion.private_rgb = Zeroable(fusion.private_rgb)
    fusion.pt_point_norm = Zeroable(fusion.pt_point_norm)
    fusion.pt_geom_proj = Zeroable(fusion.pt_geom_proj)
    fusion.img_to_pt = Zeroable(fusion.img_to_pt)
    fusion.dec_rgb = Zeroable(fusion.dec_rgb)
    fusion.dec_pt = Zeroable(fusion.dec_pt)

    def reset():
        fusion.vae.mode = None
        for m in (fusion.private_rgb, fusion.pt_point_norm, fusion.pt_geom_proj,
                  fusion.img_to_pt, fusion.dec_rgb, fusion.dec_pt):
            m.zero = False

    results = {}
    for variant in ("normal", "rgb_only", "pt_only", "zero_shared_h"):
        reset()
        if variant == "rgb_only":
            fusion.vae.mode = "zero_T_P"
            fusion.pt_point_norm.zero = True
            fusion.pt_geom_proj.zero = True
        elif variant == "pt_only":
            fusion.vae.mode = "zero_T_I"
            fusion.private_rgb.zero = True
            fusion.img_to_pt.zero = True
        elif variant == "zero_shared_h":
            fusion.dec_rgb.zero = True
            fusion.dec_pt.zero = True
        canvases, cm_pt = BA.collect_canvases(
            args, device, extractor, adapter, fusion, val_loader
        )
        r = BA.metrics(canvases, cm_pt, args.num_classes)
        results[variant] = r
        print(f"[{variant}] fg={r['fg_miou']:.4f} "
              f"(img={r['fg_img_miou']:.4f}, pt={r['fg_pt_miou']:.4f})",
              flush=True)

    reset()
    weights = fusion_weight_stats(
        args, device, extractor, adapter, fusion, val_loader, cli.limit_val
    )
    print("[gPoE] w_I mean=%.4f p50=%.4f | w_P mean=%.4f"
          % (weights["w_I_mean"], weights["w_I_quantiles"]["p50"],
             weights["w_P_mean"]), flush=True)

    payload = {
        "checkpoint": str(cli.checkpoint),
        "classes": [cfg.name_of(i) for i in range(cfg.num_classes)],
        "val_split": args.val_split,
        "results": results,
        "gpoe_weights": weights,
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
