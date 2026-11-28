"""Shared checkpoint/build helpers for the analysis utilities."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train as T
from dataset.classes import load_classes


def build_args(cli) -> tuple[argparse.Namespace, dict]:
    try:  # torch >= 2.0
        ckpt = torch.load(cli.checkpoint, map_location="cpu",
                          weights_only=False)
    except TypeError:  # torch 1.13
        ckpt = torch.load(cli.checkpoint, map_location="cpu")
    cfg = load_classes(cli.classes)
    args = T.parse_args(["--data-root", cli.data_root,
                         "--classes", cli.classes])
    for key, value in ckpt.get("args", {}).items():
        setattr(args, key, value)
    # Archived pre-hybrid checkpoints have no flag and must use the legacy
    # scalar point-variance head even though the new default config is hybrid.
    args.hybrid_variance = bool(ckpt.get("args", {}).get("hybrid_variance", False))
    args.data_root = cli.data_root
    args.classes = cli.classes
    args.num_classes = cfg.num_classes
    args.batch_size = 1
    args.num_workers = 0
    args.limit_batches = 0
    args.device = cli.device
    args.checkpoint = cli.checkpoint
    return args, ckpt


def build_model(args, device):
    train_loader, val_loader, meta = T.build_native_loaders(args)
    extractor, adapter, fusion, criterion = T.build_components_native(
        args, device, meta
    )
    T.load_checkpoint(args.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    adapter.eval()
    fusion.eval()
    return extractor, adapter, fusion, criterion, train_loader, val_loader
