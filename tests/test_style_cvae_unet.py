"""CPU smoke tests for the global style CVAE + FiLM U-Net branch."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oqpf.native_fusion import TokenOQPFFusionBlock
from oqpf.native_losses import TokenOQPFLoss


class StyleCVAEUNetTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.b, self.n = 1, 16
        self.d, self.c, self.p = 32, 5, 8
        self.model = TokenOQPFFusionBlock(
            rgb_dim=768,
            pt_dim=1152,
            d=self.d,
            latent=8,
            num_classes=self.c,
            vae_hidden=16,
            pt_knn=4,
            patch_size=self.p,
            local_radius=0,
            local_radius_rgb=0,
            local_radius_point=0,
            style_dim=32,
        )
        self.coords = torch.tensor(
            [[[i, j] for i in range(4) for j in range(4)]],
            dtype=torch.long,
        )
        self.mask = torch.ones(self.b, self.n, dtype=torch.bool)
        self.roi_labels = torch.randint(0, self.c, (self.b, 32, 32))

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
            rgb_patches=torch.randn(
                self.b, self.n, 3, self.p, self.p
            ),
            **kwargs,
        )

    def test_training_posterior_unet_and_style_kl(self):
        self.model.train()
        out = self._forward(
            roi_labels=self.roi_labels,
            roi_boxes=torch.tensor([[0, 0, 4, 4]]),
            num_samples=1,
        )
        self.assertEqual(tuple(out["img_logits"].shape),
                         (1, self.c, 32, 32))
        self.assertEqual(tuple(out["z_style"].shape), (1, 1, 32))
        self.assertIsNotNone(out["mu_post"])

        criterion = TokenOQPFLoss(
            w_seg=1.0,
            w_seg_shared=0.0,
            w_cal=0.0,
            w_kl=0.0,
            w_quality=0.0,
            w_priv=0.0,
            w_align=0.0,
            w_kl_style=0.01,
        )
        losses = criterion(
            out,
            torch.randint(0, self.c, (1, self.n, self.p, self.p)),
            [],
            self.mask,
            img_token_valid=self.mask,
            point_valid=[],
            has_point_ctx=out["has_point_ctx"],
            roi_labels=self.roi_labels,
            roi_boxes=torch.tensor([[0, 0, 4, 4]]),
            style_kl_scale=1.0,
        )
        self.assertGreater(float(losses["kl_style"].detach()), 0.0)
        losses["total"].backward()
        self.assertGreater(
            float(self.model.style_cvae.posterior_encoder.net[0]
                  .weight.grad.abs().sum()), 0.0
        )
        self.assertGreater(
            float(self.model.style_unet.film1.proj.weight.grad.abs().sum()),
            0.0,
        )

    def test_inference_prior_mc(self):
        self.model.eval()
        with torch.no_grad():
            out = self._forward(num_samples=8)
        self.assertIsNone(out["mu_post"])
        self.assertEqual(tuple(out["img_probs_mc"].shape),
                         (1, 8, self.c, 32, 32))
        self.assertEqual(tuple(out["img_uncertainty"].shape), (1, 32, 32))
        self.assertEqual(tuple(out["z_style"].shape), (1, 8, 32))
        prob_sum = out["img_probs_mc"].sum(2)
        self.assertTrue(torch.allclose(
            prob_sum, torch.ones_like(prob_sum), atol=1e-5
        ))
        self.assertTrue(torch.isfinite(out["img_uncertainty"]).all())


if __name__ == "__main__":
    unittest.main()