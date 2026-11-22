"""Masked-convolution invariance tests for the post-decomposition heads.

Every valid output must be independent of the content of the invalid patches,
both in the 3x3 image decoder and in the point kNN propagation.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from oqpf.fusion import (  # noqa: E402
    MaskedConvBlock,
    MaskedStem,
    PointFeaturePropagation,
    ResidualBlock2d,
)


def _assert_invalid_does_not_leak(module, channels: int, size: int = 12):
    module.eval()
    mask = torch.ones(1, 1, size, size)
    mask[..., 4:8, 4:8] = 0.0
    valid = mask.bool()

    x = torch.randn(1, channels, size, size)
    x2 = x.clone()
    x2[..., 4:8, 4:8] = torch.randn_like(x2[..., 4:8, 4:8])

    with torch.no_grad():
        y1, _ = module(x, mask)
        y2, _ = module(x2, mask)

    diff = (y1 - y2).abs()[valid.expand_as(y1)].max().item()
    assert diff < 1e-5


def test_masked_stem_ignores_invalid_patches():
    _assert_invalid_does_not_leak(MaskedStem(16), 16)


def test_masked_conv_block_ignores_invalid_patches():
    _assert_invalid_does_not_leak(MaskedConvBlock(16, 8), 16)


def test_masked_residual_ignores_invalid_patches():
    _assert_invalid_does_not_leak(ResidualBlock2d(16), 16)


def test_point_knn_ignores_invalid_neighbours():
    torch.manual_seed(0)
    pfp = PointFeaturePropagation(channels=8, k=4).eval()
    xyz = torch.randn(1, 60, 3)
    feat = torch.randn(1, 60, 8)
    valid = torch.ones(1, 60, dtype=torch.bool)
    valid[:, 10:20] = False

    feat2 = feat.clone()
    feat2[:, 10:20] = torch.randn_like(feat2[:, 10:20])
    with torch.no_grad():
        out1 = pfp(xyz, feat, valid=valid)
        out2 = pfp(xyz, feat2, valid=valid)

    diff = (out1 - out2).abs()[valid.unsqueeze(-1).expand_as(out1)].max().item()
    assert diff < 1e-5
