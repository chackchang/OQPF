"""CPU smoke tests for the pure quality-guided dual-stream U-Net."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oqpf.native_losses import PureDualUNetLoss
from oqpf.native_fusion import PureDualUNet


class PureDualUNetTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.b, self.n, self.p = 1, 16, 8
        self.c, self.npts = 5, 8
        self.model = PureDualUNet(
            num_classes=self.c, patch_size=self.p, style_dim=8,
            c1=8, c2=16, c4=32, c8=32,
            use_style=True, use_pt_feat=True,
        )
        self.coords = torch.tensor(
            [[[i, j] for i in range(4) for j in range(4)]],
            dtype=torch.long,
        )
        self.mask = torch.ones(self.b, self.n, dtype=torch.bool)
        self.uv = torch.rand(self.npts, 2) * 32
        self.tok = torch.arange(self.npts) % self.n
        self.pvalid = torch.ones(self.npts, dtype=torch.bool)
        self.roi_labels = torch.randint(0, self.c, (1, 32, 32))

    def _forward(self, **kwargs):
        return self.model(
            torch.randn(self.b, self.n, 768),
            torch.randn(self.b, self.n, 1152),
            self.coords,
            self.mask,
            torch.ones(self.b, self.n, dtype=torch.bool),
            (16, 16),
            pt_geom_tokens=torch.randn(self.b, self.n, 20),
            quality=torch.rand(self.b, self.n, 1),
            r_p=torch.rand(self.b, self.n, 3),
            rgb_patches=torch.randn(self.b, self.n, 3, self.p, self.p),
            point_feat=[torch.randn(1, 1152, self.npts)],
            point_xyz=[torch.randn(1, self.npts, 3)],
            point_geom=[torch.randn(1, self.npts, 10)],
            point_uv=[self.uv],
            point_token=[self.tok],
            point_valid=[self.pvalid],
            **kwargs,
        )

    def test_train_backward(self):
        self.model.train()
        out = self._forward(roi_labels=self.roi_labels)
        self.assertEqual(tuple(out["img_logits"].shape), (1, self.c, 32, 32))
        criterion = PureDualUNetLoss(
            w_seg=1.0, w_quality=1.0, w_kl_style=0.005
        )
        losses = criterion(
            out,
            torch.randint(0, self.c, (1, self.n, self.p, self.p)),
            [torch.randint(0, self.c, (self.npts,))],
            self.mask,
            img_token_valid=self.mask,
            point_valid=[self.pvalid],
            roi_labels=self.roi_labels,
        )
        losses["total"].backward()
        self.assertGreater(float(losses["kl_style"].detach()), 0.0)
        self.assertGreater(
            float(self.model.rgb_encoder.e1.conv1.weight.grad.abs().sum()), 0.0
        )
        self.assertGreater(
            float(self.model.pt_encoder.e1.conv1.weight.grad.abs().sum()), 0.0
        )
        self.assertGreater(
            float(self.model.quality_convs[0].weight.grad.abs().sum()), 0.0
        )
        self.assertGreater(
            float(self.model.decoder.film1.proj.weight.grad.abs().sum()), 0.0
        )
        self.assertGreater(
            float(self.model.bottleneck_aspp.fuse[0].weight.grad.abs().sum()),
            0.0,
        )
        self.assertGreater(
            float(self.model.style_cvae.posterior_encoder.net[0]
                  .weight.grad.abs().sum()), 0.0
        )
        self.assertGreater(
            float(self.model.img_head.weight.grad.abs().sum()), 0.0
        )
        self.assertGreater(
            float(self.model.point_head[0].weight.grad.abs().sum()), 0.0
        )

    def test_balanced_point_mask(self):
        criterion = PureDualUNetLoss(
            pt_balance_ratio=1.0, pt_rare_classes=[2]
        )
        target = torch.tensor([0, 0, 1, 1, 1, 1, 2, 2])
        mask = torch.ones(8, dtype=torch.bool)
        balanced = criterion._balanced_point_mask(target, mask)
        self.assertTrue(bool(balanced[target == 2].all()))
        self.assertEqual(int(balanced.sum()), 4)

    def test_quality_gate_shallow_mask_and_deep_floor(self):
        qmap = torch.zeros(1, 4, 8, 8)
        shallow = self.model.quality_gate(qmap, 0)
        self.assertEqual(float(shallow.detach().abs().max()), 0.0)
        deep = self.model.quality_gate(qmap, 2)
        floor = torch.sigmoid(self.model.gate_floors[2]).detach()
        self.assertTrue(bool((deep >= floor).all()))
        qmap[:, 3] = 1.0
        self.assertGreater(
            float(self.model.quality_gate(qmap, 0).detach().max()), 0.0
        )

    def test_mc_inference(self):
        self.model.eval()
        with torch.no_grad():
            out = self._forward(num_samples=8)
        self.assertEqual(tuple(out["img_probs_mc"].shape),
                         (1, 8, self.c, 32, 32))
        self.assertEqual(tuple(out["img_uncertainty"].shape),
                         (1, 1, 32, 32))
        self.assertEqual(tuple(out["z_style"].shape), (1, 8, 8))
        self.assertEqual(tuple(out["pt_logits"][0].shape),
                         (1, self.npts, self.c))
        self.assertEqual(tuple(out["pt_uncertainty"][0].shape),
                         (1, self.npts))
        prob_sum = out["img_probs_mc"].sum(2)
        self.assertTrue(torch.allclose(
            prob_sum, torch.ones_like(prob_sum), atol=1e-5
        ))
        self.assertTrue(torch.isfinite(out["img_uncertainty"]).all())


if __name__ == "__main__":
    unittest.main()