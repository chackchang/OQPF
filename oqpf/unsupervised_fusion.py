"""Unsupervised cross-modal reconstruction for MVTec 3D-AD.

Local-to-Global Hierarchy
-------------------------
1. **Local high-resolution detail** — the symmetric dual-stream U-Net keeps the
   native 8x8 sparse alignment through ``NativeAdapter`` and preserves micron
   scale geometry/texture with 1x -> 1/8x residual encoders.
2. **Sensor-degradation defence** — the observation quality gate estimates
   local point density, hole rate and plane residual without labels and adjusts
   the point fusion weight ``w_l``.  The same ``w_1`` map is used to attenuate
   false 3D errors caused by scan blind spots and noise.
3. **Instance-level normal-style generation** — a global-pooled 1/8x bottleneck
   removes local position and encodes the object's macro appearance/process
   style through ``PriorStyleEncoder``.  Training only on ``train/good`` anchors
   the resampled latent ``z`` on the normal process manifold; FiLM modulation
   turns the decoder into an instance-conditioned normal generator that repairs
   masked/anomalous regions.  At inference ``K=4`` prior samples provide a
   cross-sample reconstruction std used to calibrate normal texture variation.

Only reconstruction heads are kept; the supervised label/posterior style
encoders and per-point classification heads are intentionally removed.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from oqpf.native_fusion import (
    BottleneckASPP,
    PointUNetEncoder,
    PriorStyleEncoder,
    StyleModulatedUNetDecoder,
    _ResidualEncoderBlock,
)


class UnsupPureDualUNet(nn.Module):
    def __init__(
        self, rgb_dim: int = 768, pt_dim: int = 1152,
        patch_size: int = 8, style_dim: int = 32,
        c1: int = 32, c2: int = 64, c4: int = 128, c8: int = 256,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.style_dim = int(style_dim)
        self.c1, self.c2, self.c4, self.c8 = c1, c2, c4, c8

        self.rgb_encoder = nn.Module()
        self.rgb_encoder.e1 = _ResidualEncoderBlock(3, c1, stride=1)
        self.rgb_encoder.e2 = _ResidualEncoderBlock(c1, c2, stride=2)
        self.rgb_encoder.e4 = _ResidualEncoderBlock(c2, c4, stride=2)
        self.rgb_encoder.e8 = _ResidualEncoderBlock(c4, c8, stride=2)
        self.pt_encoder = PointUNetEncoder(11, c1, c2, c4, c8)

        self.rgb_token_proj = nn.Linear(rgb_dim, c8)
        self.pt_token_proj = nn.Linear(pt_dim, c8)
        self.pt_geom_token_proj = nn.Linear(20, c8)
        self.quality_convs = nn.ModuleList([
            nn.Conv2d(4, 1, 1) for _ in range(4)
        ])
        self.gate_floors = nn.Parameter(torch.full((4,), -0.5))
        self.fuse_convs = nn.ModuleList([
            nn.Conv2d(2 * c1, 2 * c1, 1),
            nn.Conv2d(2 * c2, 2 * c2, 1),
            nn.Conv2d(2 * c4, 2 * c4, 1),
            nn.Conv2d(2 * c8, 2 * c8, 1),
        ])
        self.bottleneck_aspp = BottleneckASPP(2 * c8, 128)
        self.style_prior = PriorStyleEncoder(4 * c8, style_dim, hidden=128)
        self.decoder = StyleModulatedUNetDecoder(
            c1, c2, c4, c8, style_dim, c_hr=32
        )
        self.rgb_head = nn.Conv2d(32, 3, 3, padding=1)
        self.depth_head = nn.Conv2d(32, 1, 3, padding=1)
        self.feat_head = nn.Conv2d(2 * c8, c8, 1)
        self.quality_head = nn.Sequential(
            nn.Linear(pt_dim + 20, 128), nn.GELU(), nn.Linear(128, 1)
        )

    def quality_gate(self, qmap: torch.Tensor, level: int = 0) -> torch.Tensor:
        floor = torch.sigmoid(self.gate_floors[level])
        gate = floor + (1.0 - floor) * torch.sigmoid(
            self.quality_convs[level](qmap)
        )
        if level < 2:
            gate = gate * qmap[:, 3:4]
        return gate

    def _rgb_canvas(self, patches, coords, y0, x0, y1, x1):
        p = self.patch_size
        bh, bw = y1 - y0, x1 - x0
        rel = coords - coords.new_tensor([y0, x0])
        grid = patches.new_zeros((3, bh, bw, p * p))
        grid[:, rel[:, 0], rel[:, 1], :] = patches.reshape(
            patches.shape[0], 3, p * p
        ).permute(1, 0, 2)
        return F.fold(
            grid.permute(0, 3, 1, 2).reshape(1, 3 * p * p, bh * bw),
            output_size=(bh * p, bw * p), kernel_size=p, stride=p,
        )[0]

    def _token_grid(self, feat, coords, y0, x0, y1, x1):
        gy, gx = y1 - y0, x1 - x0
        rel = coords - coords.new_tensor([y0, x0])
        grid = feat.new_zeros((feat.shape[-1], gy, gx))
        grid[:, rel[:, 0], rel[:, 1]] = feat.transpose(0, 1)
        return grid

    def _point_canvas(self, geom, uv, valid, y0, x0, y1, x1):
        p = self.patch_size
        h, w = (y1 - y0) * p, (x1 - x0) * p
        canvas = geom.new_zeros((11, h, w))
        u = torch.floor(uv[:, 0]).long() - x0 * p
        v = torch.floor(uv[:, 1]).long() - y0 * p
        inside = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not bool(inside.any()):
            return canvas
        idx = (v[inside] * w + u[inside]).long()
        vals = torch.cat(
            [geom[inside], geom.new_ones((int(inside.sum()), 1))], dim=-1
        )
        canvas.reshape(11, -1).index_add_(1, idx, vals.transpose(0, 1))
        count = geom.new_zeros(h * w).index_add_(
            0, idx, geom.new_ones(int(inside.sum()))
        )
        canvas[:10] /= count.clamp_min(1.0).view(1, h, w)
        canvas[10] = (count > 0).to(geom.dtype).view(h, w)
        return canvas

    def _target_features(self, clean, patch_coords, token_mask, grid_size):
        valid = token_mask[0].bool()
        if not bool(valid.any()):
            return None
        coords = patch_coords[0][valid].long()
        y0, x0 = int(coords[:, 0].min()), int(coords[:, 1].min())
        y1 = int(coords[:, 0].max()) + 1
        x1 = int(coords[:, 1].max()) + 1
        with torch.no_grad():
            rgb8 = self._token_grid(
                self.rgb_token_proj(clean["rgb_tokens"][0][valid]),
                coords, y0, x0, y1, x1,
            )
            pt8 = self._token_grid(
                self.pt_token_proj(clean["pt_tokens"][0][valid]),
                coords, y0, x0, y1, x1,
            )
            pt8 = pt8 + self._token_grid(
                self.pt_geom_token_proj(clean["pt_geom_tokens"][0][valid]),
                coords, y0, x0, y1, x1,
            )
        return (rgb8 + pt8).detach()

    def forward(
        self, rgb_tokens, pt_tokens, patch_coords, token_mask,
        token_has_point, grid_size, pt_geom_tokens=None, quality=None,
        r_p=None, rgb_patches=None, num_samples: int = 1,
        point_geom=None, point_uv=None, point_valid=None,
        clean_tokens=None,
    ):
        if rgb_tokens.shape[0] != 1:
            raise ValueError("UnsupPureDualUNet expects batch_size=1")
        if r_p is None:
            r_p = rgb_tokens.new_zeros((1, rgb_tokens.shape[1], 3))
        if quality is None:
            quality = rgb_tokens.new_zeros((1, rgb_tokens.shape[1], 1))

        valid = token_mask[0].bool()
        if not bool(valid.any()):
            raise ValueError("empty token mask")
        coords = patch_coords[0][valid].long()
        y0, x0 = int(coords[:, 0].min()), int(coords[:, 1].min())
        y1 = int(coords[:, 0].max()) + 1
        x1 = int(coords[:, 1].max()) + 1

        if rgb_patches is None:
            canvas = rgb_tokens.new_zeros(
                (3, (y1 - y0) * self.patch_size, (x1 - x0) * self.patch_size)
            )
        else:
            canvas = self._rgb_canvas(
                rgb_patches[0][valid], coords, y0, x0, y1, x1
            )
        if point_geom is not None and point_uv is not None:
            pv = point_valid[0] if point_valid is not None else torch.ones(
                point_uv[0].shape[0], dtype=torch.bool,
                device=point_uv[0].device,
            )
            pt_canvas = self._point_canvas(
                point_geom[0][0], point_uv[0], pv, y0, x0, y1, x1
            )
        else:
            pt_canvas = rgb_tokens.new_zeros(
                (11, (y1 - y0) * self.patch_size,
                 (x1 - x0) * self.patch_size)
            )

        e1 = self.rgb_encoder.e1(canvas.unsqueeze(0))[0]
        e2 = self.rgb_encoder.e2(e1.unsqueeze(0))[0]
        e4 = self.rgb_encoder.e4(e2.unsqueeze(0))[0]
        e8 = self.rgb_encoder.e8(e4.unsqueeze(0))[0]
        q1 = self.pt_encoder.e1(pt_canvas.unsqueeze(0))[0]
        q2 = self.pt_encoder.e2(q1.unsqueeze(0))[0]
        q4 = self.pt_encoder.e4(q2.unsqueeze(0))[0]
        q8 = self.pt_encoder.e8(q4.unsqueeze(0))[0]

        rgb8 = self._token_grid(
            self.rgb_token_proj(rgb_tokens[0][valid]),
            coords, y0, x0, y1, x1,
        )
        pt8 = self._token_grid(
            self.pt_token_proj(pt_tokens[0][valid]),
            coords, y0, x0, y1, x1,
        )
        if pt_geom_tokens is not None:
            pt8 = pt8 + self._token_grid(
                self.pt_geom_token_proj(pt_geom_tokens[0][valid]),
                coords, y0, x0, y1, x1,
            )
        e8 = e8 + rgb8
        q8 = q8 + pt8

        qh = torch.cat([
            r_p[0][valid],
            token_has_point[0][valid].float().unsqueeze(-1),
        ], dim=-1)
        qmap8 = self._token_grid(qh, coords, y0, x0, y1, x1)
        qmap1 = F.interpolate(
            qmap8.unsqueeze(0), size=canvas.shape[-2:], mode="nearest"
        )[0]
        qmap2 = F.interpolate(
            qmap1.unsqueeze(0), size=e2.shape[-2:], mode="area"
        )[0]
        qmap4 = F.interpolate(
            qmap1.unsqueeze(0), size=e4.shape[-2:], mode="area"
        )[0]
        qmap8 = F.interpolate(
            qmap1.unsqueeze(0), size=e8.shape[-2:], mode="area"
        )[0]
        w1 = self.quality_gate(qmap1.unsqueeze(0), 0)[0]
        w2 = self.quality_gate(qmap2.unsqueeze(0), 1)[0]
        w4 = self.quality_gate(qmap4.unsqueeze(0), 2)[0]
        w8 = self.quality_gate(qmap8.unsqueeze(0), 3)[0]

        f1 = self.fuse_convs[0](
            torch.cat([e1, w1 * q1], dim=0).unsqueeze(0)
        )[0]
        f2 = self.fuse_convs[1](
            torch.cat([e2, w2 * q2], dim=0).unsqueeze(0)
        )[0]
        f4 = self.fuse_convs[2](
            torch.cat([e4, w4 * q4], dim=0).unsqueeze(0)
        )[0]
        f8 = self.fuse_convs[3](
            torch.cat([e8, w8 * q8], dim=0).unsqueeze(0)
        )[0]
        f8 = self.bottleneck_aspp(f8.unsqueeze(0))[0]

        mean = f8.unsqueeze(0).mean(dim=(2, 3))
        maxv = f8.unsqueeze(0).amax(dim=(2, 3))
        mu, logvar = self.style_prior(torch.cat([mean, maxv], dim=-1))
        logvar = logvar.clamp(-10.0, 10.0)
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(-1).mean()

        k = 1 if self.training else max(1, int(num_samples))
        eps = torch.randn(
            (1, k, self.style_dim), device=mu.device, dtype=mu.dtype
        )
        z = mu.unsqueeze(1) + (0.5 * logvar).exp().unsqueeze(1) * eps
        hr = self.decoder(
            f8.unsqueeze(0), f4.unsqueeze(0), f2.unsqueeze(0),
            f1.unsqueeze(0), z,
        )[0]                                      # [k, 32, H, W]
        rgb_rec = self.rgb_head(hr)                # [k, 3, H, W]
        depth_rec = self.depth_head(hr)            # [k, 1, H, W]
        feat_rec = self.feat_head(f8.unsqueeze(0))  # [1, c8, h8, w8]

        geom_tokens = (
            pt_geom_tokens if pt_geom_tokens is not None
            else pt_tokens.new_zeros((1, pt_tokens.shape[1], 20))
        )
        s_hat = self.quality_head(
            torch.cat([pt_tokens, geom_tokens], dim=-1)
        )
        target = self._target_features(
            clean_tokens, patch_coords, token_mask, grid_size
        ) if clean_tokens is not None else None

        box = torch.tensor(
            [[y0, x0, y1 - y0, x1 - x0]],
            dtype=torch.long, device=rgb_tokens.device,
        )
        return {
            "rgb_rec_mean": rgb_rec.mean(0, keepdim=True),
            "rgb_rec_std": rgb_rec.std(0, keepdim=True, unbiased=False),
            "depth_rec_mean": depth_rec.mean(0, keepdim=True),
            "depth_rec_std": depth_rec.std(0, keepdim=True, unbiased=False),
            "feat_rec": feat_rec,
            "feat_target": target,
            "w1": w1.unsqueeze(0),
            "s_hat": s_hat,
            "s_P": quality,
            "token_mask": token_mask,
            "token_has_point": token_has_point,
            "kl": kl,
            "box": box,
            "rgb_rec_samples": rgb_rec,
            "depth_rec_samples": depth_rec,
        }