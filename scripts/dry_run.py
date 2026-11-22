"""End-to-end dry run with synthetic image + organized point cloud.

Runs the real pipeline on CPU with random weights and CPU shims for the
pointnet2/knn CUDA extensions:

    PatchFeatureExtractor -> M3DMAdapter -> OQPFFusionBlock -> OQPFLoss
    -> backward -> optimizer step -> evaluate

This checks shapes, devices, label alignment and the full forward/backward
path. It is not a scientific experiment.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# CPU shims must be importable before oqpf.backbones imports pointnet2_ops.
sys.path.insert(0, str(ROOT / "tests" / "cpu_shims"))
sys.path.insert(0, str(ROOT))

import torch

import train  # noqa: E402


def make_sample(root: Path, size: int = 224) -> None:
    directory = root / "train" / "sample0"
    directory.mkdir(parents=True, exist_ok=True)

    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[size // 3 : 2 * size // 3, size // 3 : 2 * size // 3] = (180, 120, 80)
    Image.fromarray(rgb).save(directory / "rgb.png")

    xyz = np.zeros((size, size, 3), dtype=np.float32)
    lo, hi = size // 4, 3 * size // 4
    ys, xs = np.mgrid[lo:hi, lo:hi]
    xyz[lo:hi, lo:hi, 0] = xs / size + 0.1
    xyz[lo:hi, lo:hi, 1] = ys / size + 0.1
    xyz[lo:hi, lo:hi, 2] = 0.5 + 0.01 * np.random.randn(hi - lo, hi - lo)
    np.save(directory / "xyz.npy", xyz)

    label = np.zeros((size, size), dtype=np.uint8)
    label[size // 3 : 2 * size // 3, size // 3 : 2 * size // 3] = 1
    label[size // 2 : size // 2 + 20, size // 2 : size // 2 + 20] = 2
    Image.fromarray(label).save(directory / "label.png")


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        make_sample(tmp_path)

        args = train.parse_args(
            [
                "--data-root", str(tmp_path),
                "--val-split", "",
                "--device", "cpu",
                "--num-group", "256",
                "--group-size", "64",
                "--d", "128",
                "--latent", "64",
                "--vae-hidden", "64",
                "--pt-knn", "8",
                "--epochs", "1",
                "--limit-batches", "1",
                "--log-every", "1",
                "--out-dir", str(tmp_path / "out"),
                "--rgb-ckpt", "",
                "--no-rgb-pretrained",
                "--no-point-pretrained",
                "--finetune-point-blocks", "12",
                "--finetune-point-stem",
            ]
        )

        device = torch.device("cpu")
        train_loader, _ = train.build_loaders(args)
        extractor, adapter, fusion, criterion = train.build_components(args, device)
        optimizer = train.build_optimizer(extractor, fusion, args)

        print("[dry-run] model built; running one training step")
        train_metrics = train.train_one_epoch(
            train_loader, extractor, adapter, fusion, criterion,
            optimizer, device, args, epoch=0,
        )
        print("[dry-run] train:", {k: round(v, 4) for k, v in train_metrics.items()})

        eval_metrics = train.evaluate(
            train_loader, extractor, adapter, fusion, criterion, device, args
        )
        print("[dry-run] eval:", {k: round(v, 4) for k, v in eval_metrics.items()})
        print("[dry-run] OK")


if __name__ == "__main__":
    main()
