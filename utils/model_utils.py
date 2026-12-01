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
    args.data_root = cli.data_root
    args.classes = cli.classes
    args.num_classes = cfg.num_classes
    args.batch_size = 1
    args.num_workers = 0
    args.limit_batches = 0
    args.device = cli.device
    args.checkpoint = cli.checkpoint
    return args, ckpt


def _load_legacy_geom(path, extractor, fusion, adapter=None):
    """Load a pre-token-geometry checkpoint into the current r5 block.

    Old runs used a 6-D per-point descriptor and no token-level geometry.
    The first six columns of the new 10-D descriptor are exactly the old
    ``[xyz, xyz - mean(k=16)]``, so the old projector is copied into the
    first six columns and the remaining four are zeroed.  The token-geometry
    and VAE presence heads are forced to a zero residual, which reproduces
    the legacy forward pass.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["fusion"]
    model = fusion.state_dict()
    adapted = {}
    skipped = []
    for k, v in state.items():
        if k not in model:
            skipped.append(k)
            continue
        if k == "pt_geom_proj.0.weight" and v.shape != model[k].shape:
            w = model[k].clone()
            w.zero_()
            w[:, : v.shape[1]] = v
            adapted[k] = w
        elif v.shape == model[k].shape:
            adapted[k] = v
        else:
            skipped.append(k)
    missing, unexpected = fusion.load_state_dict(adapted, strict=False)
    with torch.no_grad():
        if hasattr(fusion, "token_geom_proj"):
            fusion.token_geom_proj[0].weight.zero_()
            fusion.token_geom_proj[0].bias.zero_()
            fusion.token_geom_proj[1].weight.fill_(1.0)
            fusion.token_geom_proj[1].bias.zero_()
        if hasattr(fusion.vae.point, "presence_head"):
            fusion.vae.point.presence_head[-1].weight.zero_()
            fusion.vae.point.presence_head[-1].bias.zero_()
    if "point_backbone" in ckpt:
        extractor.backbone.xyz_backbone.load_state_dict(
            ckpt["point_backbone"], strict=False
        )
    if adapter is not None and "adapter" in ckpt:
        adapter.load_state_dict(ckpt["adapter"], strict=False)
    print(f"[legacy-geom] {path}: adapted={len(adapted)} skipped={len(skipped)} "
          f"fusion_missing={len(missing)} unexpected={len(unexpected)}")
    return ckpt


def build_model(args, device, legacy_geom=False):
    train_loader, val_loader, meta = T.build_native_loaders(args)
    extractor, adapter, fusion, criterion = T.build_components_native(
        args, device, meta
    )
    if legacy_geom:
        _load_legacy_geom(args.checkpoint, extractor, fusion, adapter)
    else:
        T.load_checkpoint(args.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    adapter.eval()
    fusion.eval()
    return extractor, adapter, fusion, criterion, train_loader, val_loader
