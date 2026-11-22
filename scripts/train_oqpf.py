"""Synthetic training loop for the OQ-PF block.

Run from the repository root:
    python scripts/train_oqpf.py --steps 5

This uses random patch tensors. It is a code-path check, not a scientific
experiment: it verifies that the block and losses train without the M3DM CUDA
extensions (pointnet2_ops / knn_cuda). Replace `synthetic_batch` with
`oqpf.pfa.PatchFeatureExtractor` + `oqpf.adapter.M3DMAdapter` and your paired
RGB-point-cloud dataset for real training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script: python scripts/train_oqpf.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from oqpf.fusion import OQPFFusionBlock
from oqpf.losses import OQPFLoss


def synthetic_batch(b=2, n=56 * 56, npts=512, c=4, device="cpu"):
    rgb_patch = torch.randn(b, n, 768, device=device)
    pt_patch = torch.randn(b, n, 1152, device=device)
    pt_patch[:, :100] = 0  # empty patches
    point_patch_idx = torch.randint(0, n, (b, npts), device=device)
    img_labels = torch.randint(0, c, (b, 224, 224), device=device)
    pt_labels = torch.randint(0, c, (b, npts), device=device)
    return rgb_patch, pt_patch, point_patch_idx, img_labels, pt_labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--classes", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = OQPFFusionBlock(num_classes=args.classes, use_gate=True).to(device)
    criterion = OQPFLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(args.steps):
        rgb_patch, pt_patch, point_patch_idx, img_labels, pt_labels = synthetic_batch(
            b=args.batch, c=args.classes, device=device
        )
        out = model(rgb_patch, pt_patch, point_patch_idx, sample=True)
        losses = criterion(out, img_labels, pt_labels)
        optim.zero_grad()
        losses["total"].backward()
        optim.step()
        print(
            f"step {step:03d}",
            {k: round(float(v.detach()), 4) for k, v in losses.items()},
        )


if __name__ == "__main__":
    main()
