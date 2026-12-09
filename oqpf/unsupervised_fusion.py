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

import copy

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
        recon_mode: str = "feature",
    ):
        super().__init__()
        if recon_mode not in ("pixel", "feature", "both"):
            raise ValueError(f"unknown recon_mode: {recon_mode}")
        self.recon_mode = str(recon_mode)
        self.patch_size = int(patch_size)
        self.style_dim = int(style_dim)
        self.c1, self.c2, self.c4, self.c8 = c1, c2, c4, c8

        self.rgb_encoder = nn.Module()
        self.rgb_encoder.e1 = _ResidualEncoderBlock(3, c1, stride=1)
        self.rgb_encoder.e2 = _ResidualEncoderBlock(c1, c2, stride=2)
        self.rgb_encoder.e4 = _ResidualEncoderBlock(c2, c4, stride=2)
        self.rgb_encoder.e8 = _ResidualEncoderBlock(c4, c8, stride=2)
        self.pt_encoder = PointUNetEncoder(11, c1, c2, c4, c8)

        # Frozen clean-RGB target encoder for the texture-restoration head.
        self.frozen_tex_encoder = copy.deepcopy(self.rgb_encoder.e1)
        for param in self.frozen_tex_encoder.parameters():
            param.requires_grad = False
        self.frozen_tex_encoder.eval()

        # Fixed orthogonal projections keep the semantic target label-free and
        # prevent the target from being pulled by the trainable token projectors.
        self.register_buffer(
            "sem_rgb_proj", self._frozen_proj(rgb_dim, c8, seed=11),
            persistent=False,
        )
        self.register_buffer(
            "sem_pt_proj", self._frozen_proj(pt_dim, c8, seed=23),
            persistent=False,
        )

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
        self.geom_head = nn.Conv2d(32, 10, 1)
        self.texture_head = nn.Conv2d(32, 32, 1)
        self.sem_head = nn.Conv2d(2 * c8, c8, 1)
        self.quality_head = nn.Sequential(
            nn.Linear(pt_dim + 20, 128), nn.GELU(), nn.Linear(128, 1)
        )

    @staticmethod
    def _frozen_proj(in_dim: int, out_dim: int, seed: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(int(seed))
        mat = torch.randn(in_dim, out_dim, generator=gen)
        q, _ = torch.linalg.qr(mat)
        return q[:, :out_dim].contiguous()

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
                clean["rgb_tokens"][0][valid] @ self.sem_rgb_proj,
                coords, y0, x0, y1, x1,
            )
            pt8 = self._token_grid(
                clean["pt_tokens"][0][valid] @ self.sem_pt_proj,
                coords, y0, x0, y1, x1,
            )
        return (rgb8 + pt8).detach()

    def forward(
        self, rgb_tokens, pt_tokens, patch_coords, token_mask,
        token_has_point, grid_size, pt_geom_tokens=None, quality=None,
        r_p=None, rgb_patches=None, num_samples: int = 1,
        point_geom=None, point_uv=None, point_valid=None,
        clean_tokens=None, clean_rgb_patches=None,
        clean_point_geom=None, clean_point_uv=None, clean_point_valid=None,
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

        # Deterministic style bottleneck: z = mu_prior, no random sampling.
        z = mu.unsqueeze(1)
        hr = self.decoder(
            f8.unsqueeze(0), f4.unsqueeze(0), f2.unsqueeze(0),
            f1.unsqueeze(0), z,
        )[0]                                      # [1, 32, H, W]

        geom_rec = self.geom_head(hr)[0]          # [10, H, W]
        tex_rec = self.texture_head(hr)[0]        # [32, H, W]
        sem_rec = self.sem_head(f8.unsqueeze(0))  # [1, c8, h8, w8]

        geom_target = None
        geom_valid = None
        if clean_point_geom is not None and clean_point_uv is not None:
            cpv = (
                clean_point_valid[0].bool()
                if clean_point_valid is not None else torch.ones(
                    clean_point_uv[0].shape[0], dtype=torch.bool,
                    device=clean_point_uv[0].device,
                )
            )
            clean_pt_canvas = self._point_canvas(
                clean_point_geom[0][0], clean_point_uv[0], cpv,
                y0, x0, y1, x1,
            )
            geom_target = clean_pt_canvas[:10].detach()
            geom_valid = clean_pt_canvas[10:11].detach()

        tex_target = None
        if clean_rgb_patches is not None:
            clean_canvas = self._rgb_canvas(
                clean_rgb_patches[0][valid], coords, y0, x0, y1, x1
            )
            self.frozen_tex_encoder.eval()
            with torch.no_grad():
                tex_target = self.frozen_tex_encoder(
                    clean_canvas.unsqueeze(0)
                )[0]

        sem_target = self._target_features(
            clean_tokens, patch_coords, token_mask, grid_size
        ) if clean_tokens is not None else None

        rgb_rec = depth_rec = None
        if self.recon_mode in ("pixel", "both"):
            rgb_rec = self.rgb_head(hr)            # [1, 3, H, W]
            depth_rec = self.depth_head(hr)        # [1, 1, H, W]

        geom_tokens = (
            pt_geom_tokens if pt_geom_tokens is not None
            else pt_tokens.new_zeros((1, pt_tokens.shape[1], 20))
        )
        s_hat = self.quality_head(
            torch.cat([pt_tokens, geom_tokens], dim=-1)
        )

        box = torch.tensor(
            [[y0, x0, y1 - y0, x1 - x0]],
            dtype=torch.long, device=rgb_tokens.device,
        )
        return {
            "rgb_rec_mean": (
                rgb_rec.mean(0, keepdim=True) if rgb_rec is not None else None
            ),
            "rgb_rec_std": (
                rgb_rec.std(0, keepdim=True, unbiased=False)
                if rgb_rec is not None else None
            ),
            "depth_rec_mean": (
                depth_rec.mean(0, keepdim=True) if depth_rec is not None else None
            ),
            "depth_rec_std": (
                depth_rec.std(0, keepdim=True, unbiased=False)
                if depth_rec is not None else None
            ),
            "rgb_rec_samples": rgb_rec,
            "depth_rec_samples": depth_rec,
            "geom_rec": geom_rec,
            "geom_target": geom_target,
            "geom_valid": geom_valid,
            "tex_rec": tex_rec,
            "tex_target": tex_target,
            "sem_rec": sem_rec,
            "sem_target": sem_target,
            "feat_rec": sem_rec,
            "feat_target": sem_target,
            "w1": w1.unsqueeze(0),
            "s_hat": s_hat,
            "s_P": quality,
            "token_mask": token_mask,
            "token_has_point": token_has_point,
            "kl": kl,
            "box": box,
            "z_style": z,
        }