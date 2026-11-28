"""Monitor the quality-aware gPoE fusion weights on a validation split.

The diagnostics are computed over every valid foreground token in the whole
split, not as an average of per-batch averages.  A token is valid when it both
has projected points and is inside the ROI token mask.

Usage::

    python utils/gpoe_diagnostics.py \
        --checkpoint checkpoints/oqpf_labelme_seed1024/best.pt \
        --data-root datasets/waam_official \
        --split val \
        --out checkpoints/oqpf_labelme_seed1024/gpoe_diagnostics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))

import train as T
import model_utils as MU
from dataset.classes import DEFAULT_PATH as CLASSES_PATH


@torch.no_grad()
def compute_gpoe_diagnostics(out: dict) -> dict[str, torch.Tensor]:
    """Extract per-token gPoE diagnostics for all valid foreground tokens.

    Returns one-dimensional CPU tensors.  The caller concatenates these across
    batches before computing means, quantiles and correlation.
    """
    has_point = out["has_point"].bool()
    token_mask = out["token_mask"].bool()
    valid = has_point & token_mask

    alpha_i = out["alpha_I"].float()
    alpha_p = out["alpha_P"].float()
    t_i = out["T_I"].float()
    t_p = out["T_P"].float()
    precision_i = alpha_i * t_i
    precision_p = alpha_p * t_p
    w_p = (precision_p / (precision_i + precision_p).clamp_min(1e-8)).mean(-1)

    s_p = out["s_P"].float()
    if s_p.dim() == 3:
        s_p = s_p.squeeze(-1)
    sigma_i = out["Sigma_I"].float().mean(-1)
    varsigma_p = out["varsigma_P"].float().mean(-1)
    g_i_mean = out["g_I"].float().mean(-1)

    return {
        "w_P": w_p[valid].detach().cpu(),
        "s_P": s_p[valid].detach().cpu(),
        "Sigma_I": sigma_i[valid].detach().cpu(),
        "varsigma_P": varsigma_p[valid].detach().cpu(),
        "g_I_mean": g_i_mean[valid].detach().cpu(),
    }


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float | None:
    if x.numel() < 2:
        return None
    x = x.double()
    y = y.double()
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if float(denom) <= 1e-12:
        return None
    return float((x * y).sum() / denom)


def aggregate_gpoe_diagnostics(chunks: list[dict[str, torch.Tensor]]) -> dict:
    """Aggregate per-batch token chunks over the complete split."""
    if not chunks:
        raise ValueError("no diagnostics chunks were collected")
    keys = ("w_P", "s_P", "Sigma_I", "varsigma_P", "g_I_mean")
    data = {
        key: torch.cat([chunk[key] for chunk in chunks if chunk[key].numel()])
        for key in keys
    }
    w = data["w_P"].float()
    s = data["s_P"].float()
    if w.numel() == 0:
        raise ValueError("no valid tokens with points were found")

    q10, q50, q90 = torch.quantile(
        w, torch.tensor([0.10, 0.50, 0.90], dtype=w.dtype)
    ).tolist()
    return {
        "valid_tokens": int(w.numel()),
        "batches": len(chunks),
        "w_P_mean": float(w.mean()),
        "w_P_std": float(w.std(unbiased=False)),
        "w_P_p10": float(q10),
        "w_P_p50": float(q50),
        "w_P_p90": float(q90),
        "corr_sP_wP": _pearson(s, w),
        "corr_sP_varsigmaP": _pearson(s, data["varsigma_P"].float()),
        "corr_sP_gI": _pearson(s, data["g_I_mean"].float()),
        "Sigma_I_mean": float(data["Sigma_I"].float().mean()),
        "varsigma_P_mean": float(data["varsigma_P"].float().mean()),
        "g_I_mean": float(data["g_I_mean"].float().mean()),
        "s_P_mean": float(s.mean()),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="gPoE validation diagnostics")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default=str(ROOT / "datasets/waam_official"))
    p.add_argument("--classes", default=str(CLASSES_PATH))
    p.add_argument("--split", default="val")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="")
    return p


@torch.no_grad()
def main() -> None:
    cli = build_parser().parse_args()
    args, _ = MU.build_args(SimpleNamespace(
        checkpoint=cli.checkpoint,
        data_root=cli.data_root,
        classes=cli.classes,
        device=cli.device,
    ))
    if args.val_split != cli.split:
        raise ValueError(
            f"checkpoint val_split={args.val_split!r} but --split={cli.split!r}"
        )
    device = torch.device(
        cli.device if torch.cuda.is_available() or cli.device == "cpu" else "cpu"
    )
    print(f"[gpoe] checkpoint={cli.checkpoint}", flush=True)
    print(f"[gpoe] data_root={cli.data_root} split={cli.split}", flush=True)

    extractor, adapter, fusion, _, _, val_loader = MU.build_model(args, device)
    extractor.eval()
    adapter.eval()
    fusion.eval()

    chunks = []
    for step, raw_batch in enumerate(val_loader):
        batch = T.move_native(raw_batch, device)
        out, _ = T.run_forward_native(
            batch, extractor, adapter, fusion, device, args, sample=False
        )
        chunks.append(compute_gpoe_diagnostics(out))
        if (step + 1) % 2 == 0:
            print(f"[gpoe] batches={step + 1}", flush=True)

    result = aggregate_gpoe_diagnostics(chunks)
    result.update({
        "checkpoint": cli.checkpoint,
        "split": cli.split,
        "data_root": cli.data_root,
    })
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if cli.out:
        out_path = Path(cli.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[gpoe] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
