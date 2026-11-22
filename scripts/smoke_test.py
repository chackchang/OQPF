"""Shape/loss smoke test for OQ-PF on M3DM-aligned patch tensors.

Run from the repository root:
    python scripts/smoke_test.py

It does not need pointnet2_ops or knn_cuda; it uses random patch tensors with
the dimensions produced by M3DM (rgb 768, point 1152, grid 56x56).
"""

import sys
from pathlib import Path

# Allow running as a plain script: python scripts/smoke_test.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from oqpf.fusion import OQPFFusionBlock
from oqpf.losses import OQPFLoss


def main() -> None:
    torch.manual_seed(0)
    b, n, npts = 2, 56 * 56, 512
    rgb_patch = torch.randn(b, n, 768)
    pt_patch = torch.randn(b, n, 1152)
    # Empty patches exercise the occupancy-based quality proxy.
    pt_patch[:, :100] = 0
    point_patch_idx = torch.randint(0, n, (b, npts))
    img_labels = torch.randint(0, 4, (b, 224, 224))
    pt_labels = torch.randint(0, 4, (b, npts))

    # Per-point path: PFA features [B,1152,N], normalized patch-grid coords,
    # and per-point xyz for the kNN aggregation.
    point_feat = torch.randn(b, 1152, npts)
    point_grid = torch.rand(b, npts, 1, 2) * 2 - 1
    point_xyz = torch.randn(b, npts, 3)

    for use_gate in (False, True):
        model = OQPFFusionBlock(use_gate=use_gate)
        out = model(
            rgb_patch,
            pt_patch,
            point_patch_idx,
            point_feat=point_feat,
            point_grid=point_grid,
            point_xyz=point_xyz,
            sample=True,
        )
        losses = OQPFLoss()(out, img_labels, pt_labels)
        print(f"use_gate={use_gate}")
        print(
            "  img_logits", tuple(out["img_logits"].shape),
            "pt_logits", tuple(out["pt_logits"].shape),
        )
        print(
            "  mu", tuple(out["mu"].shape),
            "Sigma", tuple(out["Sigma"].shape),
            "alpha_P", tuple(out["alpha_P"].shape),
        )
        print(
            "  varsigma_P mean", round(float(out["varsigma_P"].mean().detach()), 4),
            "s_P mean", round(float(out["s_P"].mean().detach()), 4),
        )
        print(
            "  losses", {k: round(float(v.detach()), 4) for k, v in losses.items()},
        )


if __name__ == "__main__":
    main()
