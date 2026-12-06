"""Unit tests for pose-robust point normalization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oqpf.native_adapter import NativeAdapter


def _adapter(mode: str) -> NativeAdapter:
    obj = NativeAdapter.__new__(NativeAdapter)
    obj.point_norm = mode
    obj.point_scale = [50.0, 50.0, 5.0]
    return obj


class PointNormalizationTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        xyz = torch.randn(128, 3)
        xyz[:, 2] *= 0.2
        angle = torch.tensor(0.7)
        c, s = torch.cos(angle), torch.sin(angle)
        rot = torch.tensor([
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ])
        self.xyz = xyz @ rot.T + torch.tensor([120.0, -80.0, 15.0])

    def test_pca_fixed_is_finite_and_preserves_depth(self):
        out = _adapter("pca_fixed")._normalize_points(self.xyz)
        self.assertEqual(tuple(out.shape), (128, 3))
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreater(float(out[:, 2].std()), 0.0)

    def test_iso_fixed_is_finite(self):
        out = _adapter("iso_fixed")._normalize_points(self.xyz)
        self.assertEqual(tuple(out.shape), (128, 3))
        self.assertTrue(torch.isfinite(out).all())
        expected = (self.xyz - self.xyz.mean(0)) / 50.0
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))

    def test_degenerate_cloud_falls_back(self):
        out = _adapter("pca_fixed")._normalize_points(
            torch.zeros(2, 3)
        )
        self.assertTrue(torch.isfinite(out).all())

    def test_translation_does_not_change_iso_result(self):
        a = _adapter("iso_fixed")._normalize_points(self.xyz)
        b = _adapter("iso_fixed")._normalize_points(
            self.xyz + torch.tensor([30.0, -10.0, 4.0])
        )
        self.assertTrue(torch.allclose(a, b, atol=1e-5))


if __name__ == "__main__":
    unittest.main()