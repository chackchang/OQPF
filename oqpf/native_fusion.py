"""Token-level OQ-PF fusion for native 8x8 patches.

The shared/private VAE, gPoE and reparameterized sampling operate on the last
dimension, so they work per token without modification.  The image head
predicts the 64 pixels inside every valid 8x8 token directly; the point head
predicts one class per projected 3D point.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from oqpf.point_ops import PointFeaturePropagation, mlp
from oqpf.local_mix import SparseLocalMix
from oqpf.vae import SharedPrivateVAE


def _num_groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(_num_groups(out_ch), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(_num_groups(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HighResRGBEncoder(nn.Module):
    """Three-level 1x/1/2x/1/4x edge encoder for the RoI RGB canvas."""

    def __init__(self):
        super().__init__()
        self.e1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.GroupNorm(_num_groups(32), 32),
            nn.GELU(),
        )
        self.e2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(_num_groups(64), 64),
            nn.GELU(),
        )
        self.e4 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(_num_groups(128), 128),
            nn.GELU(),
        )

    def forward(self, rgb: torch.Tensor):
        e1 = self.e1(rgb)
        e2 = self.e2(e1)
        e4 = self.e4(e2)
        return e1, e2, e4


class FiLM(nn.Module):
    """Feature-wise linear modulation with a zero-initialized identity start."""

    def __init__(self, channels: int, style_dim: int):
        super().__init__()
        self.proj = nn.Linear(style_dim, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(z).chunk(2, dim=-1)
        return (1.0 + gamma[..., None, None]) * x + beta[..., None, None]


class StyleModulatedUNetDecoder(nn.Module):
    """1/8x gPoE+prototype features -> FiLM-modulated 1x feature map."""

    def __init__(self, dim: int, style_dim: int = 32, c_hr: int = 32):
        super().__init__()
        self.style_dim = int(style_dim)
        self.c_hr = int(c_hr)
        self.in_conv = nn.Conv2d(dim, 128, 1)
        self.up4 = nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.dec4 = _ConvBlock(256, 128)
        self.dec4_noskip = _ConvBlock(128, 128)
        self.film4 = FiLM(128, style_dim)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = _ConvBlock(128, 64)
        self.dec2_noskip = _ConvBlock(64, 64)
        self.film2 = FiLM(64, style_dim)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = _ConvBlock(64, 32)
        self.dec1_noskip = _ConvBlock(32, 32)
        self.film1 = FiLM(32, style_dim)

    def forward(
        self,
        gpoe: torch.Tensor,        # [B,d+num_classes,h,w] at 1/8x
        e1: torch.Tensor | None,   # [B,32,8h,8w]
        e2: torch.Tensor | None,   # [B,64,4h,4w]
        e4: torch.Tensor | None,   # [B,128,2h,2w]
        z: torch.Tensor,           # [B,K,style_dim]
    ) -> torch.Tensor:             # [B,K,32,8h,8w]
        b, d, h, w = gpoe.shape
        k = z.shape[1]
        g = gpoe.unsqueeze(1).expand(b, k, d, h, w).reshape(b * k, d, h, w)
        has_skip = e1 is not None and e2 is not None and e4 is not None
        if has_skip:
            e1r = e1.unsqueeze(1).expand(b, k, *e1.shape[1:]).reshape(
                b * k, *e1.shape[1:]
            )
            e2r = e2.unsqueeze(1).expand(b, k, *e2.shape[1:]).reshape(
                b * k, *e2.shape[1:]
            )
            e4r = e4.unsqueeze(1).expand(b, k, *e4.shape[1:]).reshape(
                b * k, *e4.shape[1:]
            )
        zf = z.reshape(b * k, self.style_dim)

        x = self.in_conv(g)
        x = self.up4(x)
        if has_skip:
            x = F.interpolate(x, size=e4r.shape[-2:], mode="bilinear",
                              align_corners=False)
            x = self.dec4(torch.cat([x, e4r], dim=1))
        else:
            x = self.dec4_noskip(x)
        x = self.film4(x, zf)

        x = self.up2(x)
        if has_skip:
            x = F.interpolate(x, size=e2r.shape[-2:], mode="bilinear",
                              align_corners=False)
            x = self.dec2(torch.cat([x, e2r], dim=1))
        else:
            x = self.dec2_noskip(x)
        x = self.film2(x, zf)

        x = self.up1(x)
        if has_skip:
            x = F.interpolate(x, size=e1r.shape[-2:], mode="bilinear",
                              align_corners=False)
            x = self.dec1(torch.cat([x, e1r], dim=1))
        else:
            x = self.dec1_noskip(x)
        x = self.film1(x, zf)
        return x.reshape(b, k, self.c_hr, *x.shape[-2:])


class _LabelStyleEncoder(nn.Module):
    """Global label-shape feature from a dense RoI label map."""

    def __init__(self, num_classes: int, out_dim: int = 64):
        super().__init__()
        self.num_classes = int(num_classes)
        self.net = nn.Sequential(
            nn.Conv2d(self.num_classes, 16, 3, stride=2, padding=1),
            nn.GroupNorm(_num_groups(16), 16),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GroupNorm(_num_groups(32), 32),
            nn.GELU(),
            nn.Conv2d(32, out_dim, 3, stride=2, padding=1),
            nn.GroupNorm(_num_groups(out_dim), out_dim),
            nn.GELU(),
        )
        self.out_dim = int(out_dim)

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        valid = labels != 255
        safe = labels.clamp(0, self.num_classes - 1).long()
        onehot = F.one_hot(safe, self.num_classes).permute(0, 3, 1, 2)
        onehot = onehot.to(dtype=self.net[0].weight.dtype)
        onehot = onehot * valid.unsqueeze(1).to(onehot.dtype)
        feat = self.net(onehot)
        weight = F.interpolate(
            valid.unsqueeze(1).to(feat.dtype), size=feat.shape[-2:],
            mode="nearest",
        )
        return (feat * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1.0)


class PriorStyleEncoder(nn.Module):
    def __init__(self, in_dim: int, style_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * style_dim),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x).chunk(2, dim=-1)


class PosteriorStyleEncoder(nn.Module):
    def __init__(self, in_dim: int, style_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * style_dim),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x).chunk(2, dim=-1)


class GlobalBoundaryStyleCVAE(nn.Module):
    """RoI-level boundary-style CVAE aligned with Probabilistic U-Net."""

    def __init__(
        self, dim: int, num_classes: int, style_dim: int = 32,
        hidden: int = 128,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_classes = int(num_classes)
        self.style_dim = int(style_dim)
        self.prior_encoder = PriorStyleEncoder(
            2 * self.dim + self.num_classes, style_dim, hidden
        )
        self.label_encoder = _LabelStyleEncoder(num_classes)
        self.posterior_encoder = PosteriorStyleEncoder(
            2 * self.dim + self.num_classes + self.label_encoder.out_dim,
            style_dim, hidden,
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = (0.5 * logvar).exp()
        return mu + std * torch.randn_like(std)

    @staticmethod
    def sample_prior(
        mu: torch.Tensor, logvar: torch.Tensor, num_samples: int
    ) -> torch.Tensor:
        std = (0.5 * logvar).exp()
        eps = torch.randn(
            mu.shape[0], int(num_samples), mu.shape[1],
            device=mu.device, dtype=mu.dtype,
        )
        return mu.unsqueeze(1) + std.unsqueeze(1) * eps

    def forward(
        self,
        fused: torch.Tensor,             # [B,N,d]
        proto_probs: torch.Tensor,       # [B,N,C]
        token_mask: torch.Tensor,        # [B,N]
        roi_labels: torch.Tensor | None = None,
    ) -> dict:
        mask = token_mask.bool()
        w = mask.float().unsqueeze(-1)
        denom = w.sum(1).clamp_min(1.0)
        mean = (fused * w).sum(1) / denom
        neg = fused.masked_fill(~mask.unsqueeze(-1), -1e4)
        maxv = neg.amax(1)
        maxv = torch.where(
            mask.any(1, keepdim=True), maxv, torch.zeros_like(maxv)
        )
        proto_mean = (proto_probs * w).sum(1) / denom
        prior_in = torch.cat([mean, maxv, proto_mean], dim=-1)
        mu_prior, logvar_prior = self.prior_encoder(prior_in)
        logvar_prior = logvar_prior.clamp(-10.0, 10.0)

        mu_post = logvar_post = None
        if roi_labels is not None:
            label_feat = self.label_encoder(roi_labels)
            mu_post, logvar_post = self.posterior_encoder(
                torch.cat([prior_in, label_feat], dim=-1)
            )
            logvar_post = logvar_post.clamp(-10.0, 10.0)
        return {
            "mu_prior": mu_prior,
            "logvar_prior": logvar_prior,
            "mu_post": mu_post,
            "logvar_post": logvar_post,
            "prior_feat": prior_in,
        }


class DilatedRGBContextNeck(nn.Module):
    """Multi-scale dilated context on the sparse RGB token grid.

    The two branches expand the effective receptive field from 3x3 tokens
    (24x24 px) to 5x5 and 9x9 tokens (40x40 and 72x72 px).  The residual is
    zero-initialized so a checkpoint trained without this neck is unchanged
    at initialization.
    """

    def __init__(self, dim: int, groups: int = 8):
        super().__init__()
        hidden = max(dim // 2, 1)
        gn = groups if hidden % groups == 0 else 1
        self.branch_d2 = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(gn, hidden),
            nn.GELU(),
        )
        self.branch_d4 = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(gn, hidden),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.GroupNorm(groups, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
        )
        with torch.no_grad():
            self.fuse[-1].weight.zero_()
            self.fuse[-1].bias.zero_()

    def forward(
        self,
        x: torch.Tensor,                 # [B,N,D]
        coords: torch.Tensor,            # [B,N,2] global (gy,gx)
        token_mask: torch.Tensor,        # [B,N]
        grid_size: tuple[int, int],
    ) -> torch.Tensor:
        b, _, dim = x.shape
        gy, gx = int(grid_size[0]), int(grid_size[1])
        coords = coords.to(torch.long)
        out = x.clone()
        for bi in range(b):
            valid = token_mask[bi].bool()
            valid = valid & (coords[bi, :, 0] >= 0) & (
                coords[bi, :, 0] < gy
            ) & (coords[bi, :, 1] >= 0) & (coords[bi, :, 1] < gx)
            if not bool(valid.any()):
                continue
            c = coords[bi][valid]
            y0, x0 = int(c[:, 0].min()), int(c[:, 1].min())
            y1 = int(c[:, 0].max()) + 1
            x1 = int(c[:, 1].max()) + 1
            rel = c - c.new_tensor([y0, x0])
            crop = x.new_zeros((dim, y1 - y0, x1 - x0))
            crop[:, rel[:, 0], rel[:, 1]] = x[bi][valid].transpose(0, 1)
            ctx = torch.cat(
                [self.branch_d2(crop.unsqueeze(0)),
                 self.branch_d4(crop.unsqueeze(0))],
                dim=1,
            )
            ctx = self.fuse(ctx)[0]
            out[bi, valid] = out[bi, valid] + ctx[
                :, rel[:, 0], rel[:, 1]
            ].transpose(0, 1)
        return out * token_mask.unsqueeze(-1).to(out.dtype)


class TokenOQPFFusionBlock(nn.Module):
    def __init__(
        self,
        rgb_dim: int = 768,
        pt_dim: int = 1152,
        d: int = 256,
        latent: int = 128,
        num_classes: int = 4,
        vae_hidden: int = 128,
        pt_knn: int = 8,
        patch_size: int = 8,
        local_radius: int = 1,
        local_radius_rgb: int | None = None,
        local_radius_point: int | None = None,
        local_mode: str = "conv",
        local_apply_rgb: bool = True,
        local_apply_point: bool = True,
        local_scale_init: float = 0.1,
        pt_use_fused: bool = True,
        pt_mod_drop_prob: float = 0.15,
        style_dim: int = 32,
    ):
        super().__init__()
        self.d = d
        self.latent = latent
        self.num_classes = num_classes
        self.patch_size = int(patch_size)
        self.pt_mod_drop_prob = float(pt_mod_drop_prob)
        self.style_dim = int(style_dim)
        groups = 8 if d % 8 == 0 else 1

        self.rgb_proj = nn.Linear(rgb_dim, d)
        self.pt_proj = nn.Linear(pt_dim, d)
        # Token-level mean+max pooled geometry: gives the shared-point stream
        # and the gPoE a macro view of the bead depression before the local mix.
        self.token_geom_proj = nn.Sequential(
            nn.Linear(20, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        self.shared_rgb = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU())
        # Private streams are LayerNorm-ed to the same scale as the shared
        # streams; otherwise their norm grows unchecked (13 -> 50) and the
        # gated residual dominates the shared decoder.
        self.private_rgb = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))
        self.shared_pt = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU())
        # The private stream has no KL constraint; dropout keeps it from
        # memorising train-only appearance/geometry.
        self.priv_drop = nn.Dropout(p=0.4)

        self.vae = SharedPrivateVAE(
            dim=d, latent=latent, hidden=vae_hidden,
            num_classes=num_classes,
        )

        self.dec_rgb = mlp(latent, d)
        self.dec_pt = mlp(latent, d)
        self.priv_gate_rgb = nn.Sequential(
            nn.Linear(latent + d, d // 2), nn.GELU(), nn.Linear(d // 2, d)
        )
        nn.init.constant_(self.priv_gate_rgb[-1].bias, -1.0)
        r_rgb = local_radius if local_radius_rgb is None else local_radius_rgb
        r_pt = local_radius if local_radius_point is None else local_radius_point
        self.local_rgb = (
            SparseLocalMix(d, r_rgb, local_mode, local_scale_init)
            if r_rgb > 0 and local_apply_rgb else None
        )
        self.local_pt = (
            SparseLocalMix(d, r_pt, local_mode, local_scale_init)
            if r_pt > 0 and local_apply_point else None
        )
        self.rgb_context_neck = DilatedRGBContextNeck(d, groups=groups)

        self.c_hr = 32
        self.rgb_encoder = HighResRGBEncoder()
        self.style_cvae = GlobalBoundaryStyleCVAE(
            d, num_classes, style_dim=self.style_dim,
            hidden=max(128, d),
        )
        self.style_unet = StyleModulatedUNetDecoder(
            d + num_classes, style_dim=self.style_dim, c_hr=self.c_hr
        )
        self.img_head = nn.Conv2d(self.c_hr, num_classes, 3, padding=1)
        # 2D high-resolution feature -> per-point feature, zero-initialized so
        # the original v8 point head starts unchanged.
        self.img_to_pt = nn.Sequential(
            nn.Linear(self.c_hr, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        with torch.no_grad():
            self.img_to_pt[-1].weight.zero_()
            self.img_to_pt[-1].bias.zero_()
        # Channel-wise learnable blend between the image-gradient path and its
        # detached copy.  sigmoid(bias=-1.386) starts at 0.2 attached / 0.8
        # detached, so the point head initially borrows mostly frozen v8 edges.
        self.hr_pt_gate = nn.Sequential(
            nn.Linear(self.c_hr, self.c_hr // 2),
            nn.GELU(),
            nn.Linear(self.c_hr // 2, self.c_hr),
        )
        with torch.no_grad():
            self.hr_pt_gate[-1].weight.zero_()
            self.hr_pt_gate[-1].bias.fill_(-1.3862943611)
        # Point head: per-point PFA feature + point-private feature dominate;
        # the gPoE fused token feature is a small learnable residual.
        self.gamma_pt = nn.Parameter(torch.tensor(0.5))
        self.pt_use_fused = bool(pt_use_fused)
        self.pt_point_norm = nn.LayerNorm(d)
        self.pt_fused_norm = nn.LayerNorm(d)
        # Multi-scale geometry descriptor from the adapter: [xyz, micro/macro
        # local deltas, height below the bead top].
        self.pt_geom_proj = nn.Sequential(
            nn.Linear(10, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.pt_fp = PointFeaturePropagation(d, k=pt_knn, hidden=d)
        self.pt_head = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, num_classes),
        )

    def _rgb_canvas(
        self,
        patches: torch.Tensor,      # [N,3,p,p]
        coords: torch.Tensor,       # [M,2] global (gy,gx)
        y0: int, x0: int, y1: int, x1: int,
    ) -> torch.Tensor:              # [3,H_roi,W_roi]
        p = self.patch_size
        bh, bw = y1 - y0, x1 - x0
        rel = coords - coords.new_tensor([y0, x0])
        channels = patches.shape[1]
        grid = patches.new_zeros((channels, bh, bw, p * p))
        grid[:, rel[:, 0], rel[:, 1], :] = patches.reshape(
            patches.shape[0], channels, p * p
        ).permute(1, 0, 2)
        folded = F.fold(
            grid.permute(0, 3, 1, 2).reshape(
                1, channels * p * p, bh * bw
            ),
            output_size=(bh * p, bw * p),
            kernel_size=p, stride=p,
        )
        return folded[0]

    def _dense_labels_from_tokens(
        self,
        token_labels: torch.Tensor,  # [M,8,8]
        coords: torch.Tensor,        # [M,2] global (gy,gx)
        y0: int, x0: int, y1: int, x1: int,
    ) -> torch.Tensor:               # [H_roi,W_roi]
        p = self.patch_size
        h, w = (y1 - y0) * p, (x1 - x0) * p
        dense = token_labels.new_full((h, w), 255)
        rel = coords - coords.new_tensor([y0, x0])
        for k in range(rel.shape[0]):
            ry, rx = int(rel[k, 0]), int(rel[k, 1])
            dense[ry * p:(ry + 1) * p, rx * p:(rx + 1) * p] = token_labels[k]
        return dense

    def forward(
        self,
        rgb_tokens: torch.Tensor,       # [B,N,768]
        pt_tokens: torch.Tensor,        # [B,N,1152]
        patch_coords: torch.Tensor,     # [B,N,2]
        token_mask: torch.Tensor,       # [B,N]
        token_has_point: torch.Tensor,  # [B,N]
        grid_size: tuple[int, int],
        pt_geom_tokens: torch.Tensor | None = None,  # [B,N,20]
        quality: torch.Tensor | None = None,  # [B,N,1]
        r_p: torch.Tensor | None = None,        # [B,N,3]
        rgb_patches: torch.Tensor | None = None,  # [B,N,3,8,8]
        roi_labels: torch.Tensor | None = None,   # [B,H,W], 255 = padding
        img_labels: torch.Tensor | None = None,   # [B,N,8,8]
        roi_boxes: torch.Tensor | None = None,    # [B,4] (y0,x0,h,w)
        num_samples: int = 1,
        point_feat: list | None = None,
        point_xyz: list | None = None,
        point_geom: list | None = None,
        point_uv: list | None = None,
        point_token: list | None = None,
        point_valid: list | None = None,
        sample: bool = False,
        fi_mode: str = "full",
    ) -> dict:
        b, n, _ = rgb_tokens.shape
        token_mask = token_mask.bool()
        has_point = token_has_point.bool()

        x_rgb = self.rgb_proj(rgb_tokens)
        if self.local_rgb is not None:
            x_rgb, _ = self.local_rgb(
                x_rgb, patch_coords, token_mask, grid_size
            )
        x_rgb = self.rgb_context_neck(
            x_rgb, patch_coords, token_mask, grid_size
        )

        x_pt = self.pt_proj(pt_tokens)
        if pt_geom_tokens is not None:
            x_pt = x_pt + self.token_geom_proj(pt_geom_tokens)
        x_pt = x_pt * has_point.unsqueeze(-1).to(pt_tokens.dtype)
        if self.local_pt is not None:
            x_pt, has_point_ctx = self.local_pt(
                x_pt, patch_coords, token_mask, grid_size, own_valid=has_point
            )
        else:
            has_point_ctx = has_point

        if self.training and self.pt_mod_drop_prob > 0:
            drop = torch.rand(
                (b, 1), device=has_point_ctx.device
            ) < self.pt_mod_drop_prob
            has_point_ctx = has_point_ctx & ~drop

        S_I = self.shared_rgb(x_rgb)
        P_I = self.priv_drop(self.private_rgb(x_rgb))
        S_P = self.shared_pt(x_pt)

        vae_out = self.vae(
            S_I, S_P, x_pt,
            has_point=has_point, has_point_ctx=has_point_ctx,
        )
        mu_I, Sigma_I = vae_out["mu_I"], vae_out["Sigma_I"]
        mu_P, varsigma_P = vae_out["mu_P"], vae_out["varsigma_P"]
        s_hat = vae_out["s_hat"]

        if quality is None:
            occ = (pt_tokens.abs().sum(-1, keepdim=True) > 0).float()
            s_P = 1.0 - occ
        else:
            s_P = quality

        ctx = has_point_ctx.unsqueeze(-1)
        T_I = 1.0 / Sigma_I.clamp(min=1e-6)
        T_P = 1.0 / varsigma_P.clamp(min=1e-6)
        T_P_eff = T_P * ctx
        alpha_I = torch.ones_like(varsigma_P)
        alpha_P_eff = ctx.to(varsigma_P.dtype)

        Lambda = (alpha_I * T_I + alpha_P_eff * T_P_eff).clamp_min(1e-8)
        mu = (alpha_I * T_I * mu_I + alpha_P_eff * T_P_eff * mu_P) / Lambda
        Sigma = 1.0 / Lambda
        # Inference never samples: eval() forces the deterministic mean even
        # if a caller forgets to pass sample=False.
        if sample and self.training:
            h = mu + Sigma.sqrt() * torch.randn_like(Sigma)
        else:
            h = mu

        g_I = torch.sigmoid(self.priv_gate_rgb(torch.cat([h, P_I], dim=-1)))

        # Image-private diagnostics are training-only.
        if self.training and bool(token_mask.any()):
            g_I_mean = g_I[token_mask].mean().detach()
            P_I_norm = P_I[token_mask].norm(dim=-1).mean().detach()
        else:
            g_I_mean = g_I.new_zeros(())
            P_I_norm = P_I.new_zeros(())

        dec_I = self.dec_rgb(h)
        dec_P = self.dec_pt(h)
        if fi_mode == "shared":
            F_I = dec_I
        elif fi_mode == "private":
            F_I = g_I * P_I
        elif fi_mode == "full":
            F_I = dec_I + g_I * P_I
        else:
            raise ValueError(f"fi_mode must be full/shared/private, got {fi_mode!r}")
        F_P = dec_P

        proto_probs = self.vae.query_prototypes(mu, Sigma)
        style_labels = roi_labels
        if self.training and style_labels is None and img_labels is not None:
            dense = []
            for i in range(b):
                valid_i = token_mask[i].bool()
                coords_i = patch_coords[i][valid_i].to(torch.long)
                y0i, x0i = int(coords_i[:, 0].min()), int(
                    coords_i[:, 1].min()
                )
                y1i = int(coords_i[:, 0].max()) + 1
                x1i = int(coords_i[:, 1].max()) + 1
                dense.append(self._dense_labels_from_tokens(
                    img_labels[i][valid_i], coords_i,
                    y0i, x0i, y1i, x1i,
                ))
            hmax = max(x.shape[0] for x in dense)
            wmax = max(x.shape[1] for x in dense)
            style_labels = img_labels.new_full(
                (b, hmax, wmax), 255
            )
            for i, x in enumerate(dense):
                style_labels[i, : x.shape[0], : x.shape[1]] = x

        style_out = self.style_cvae(
            F_I, proto_probs, token_mask,
            roi_labels=style_labels if self.training else None,
        )
        if self.training:
            if style_out["mu_post"] is not None:
                z_style = self.style_cvae.reparameterize(
                    style_out["mu_post"], style_out["logvar_post"]
                ).unsqueeze(1)
            else:
                z_style = style_out["mu_prior"].unsqueeze(1)
            H = h.unsqueeze(1)
        else:
            k = max(1, int(num_samples))
            if k <= 1:
                z_style = style_out["mu_prior"].unsqueeze(1)
                H = mu.unsqueeze(1)
            else:
                z_style = self.style_cvae.sample_prior(
                    style_out["mu_prior"], style_out["logvar_prior"], k
                )
                eps = torch.randn(
                    b, k, n, self.latent,
                    device=mu.device, dtype=mu.dtype,
                )
                H = mu.unsqueeze(1) + Sigma.unsqueeze(1).sqrt() * eps

        k_style = z_style.shape[1]
        P_I_k = P_I.unsqueeze(1).expand(-1, k_style, -1, -1)
        g_I_k = torch.sigmoid(self.priv_gate_rgb(
            torch.cat([H, P_I_k], dim=-1)
        ))
        dec_I_k = self.dec_rgb(H)
        dec_P_k = self.dec_pt(H)
        if fi_mode == "shared":
            F_I_k = dec_I_k
        elif fi_mode == "private":
            F_I_k = g_I_k * P_I_k
        elif fi_mode == "full":
            F_I_k = dec_I_k + g_I_k * P_I_k
        else:
            raise ValueError(f"fi_mode must be full/shared/private, got {fi_mode!r}")
        F_P_k = dec_P_k
        Sigma_k = Sigma.unsqueeze(1).expand(-1, k_style, -1, -1)
        proto_probs_k = self.vae.query_prototypes(H, Sigma_k)

        gy, gx = int(grid_size[0]), int(grid_size[1])
        boxes = []
        logits_list = []
        probs_list = []
        uncertainty_list = []
        shared_logits_list = []
        hr_feats = []
        k_style = z_style.shape[1]
        for i in range(b):
            valid = token_mask[i].bool()
            if not bool(valid.any()):
                boxes.append([0, 0, 1, 1])
                logits_list.append(
                    rgb_tokens.new_zeros(
                        (self.num_classes, self.patch_size, self.patch_size)
                    )
                )
                probs_list.append(
                    rgb_tokens.new_zeros(
                        (k_style, self.num_classes,
                         self.patch_size, self.patch_size)
                    )
                )
                uncertainty_list.append(
                    rgb_tokens.new_zeros(
                        (self.patch_size, self.patch_size)
                    )
                )
                if self.training:
                    shared_logits_list.append(
                        rgb_tokens.new_zeros(
                            (self.num_classes, self.patch_size,
                             self.patch_size)
                        )
                    )
                hr_feats.append(None)
                continue
            coords = patch_coords[i][valid].to(torch.long)
            y0, x0 = coords[:, 0].min().item(), coords[:, 1].min().item()
            y1 = coords[:, 0].max().item() + 1
            x1 = coords[:, 1].max().item() + 1

            feat_grid = rgb_tokens.new_zeros(
                (self.d + self.num_classes, gy, gx)
            )
            if rgb_patches is None:
                e1 = e2 = e4 = None
            else:
                canvas = self._rgb_canvas(
                    rgb_patches[i][valid], coords, y0, x0, y1, x1
                )
                e1, e2, e4 = self.rgb_encoder(canvas.unsqueeze(0))

            logits_k = []
            hr_mean = None
            for kk in range(k_style):
                feat_grid.zero_()
                feat_grid[:, coords[:, 0], coords[:, 1]] = torch.cat(
                    [F_I_k[i, kk][valid], proto_probs_k[i, kk][valid]],
                    dim=-1,
                ).transpose(0, 1)
                gpoe_crop = feat_grid[:, y0:y1, x0:x1].unsqueeze(0)
                hr = self.style_unet(
                    gpoe_crop, e1, e2, e4,
                    z_style[i:i + 1, kk:kk + 1],
                )                                  # [1,1,32,H_roi,W_roi]
                logits_k.append(
                    self.img_head(hr.reshape(
                        1, self.c_hr, *hr.shape[-2:]
                    ))[0]
                )
                hr_mean = hr.mean(1) if hr_mean is None else (
                    hr_mean + hr.mean(1)
                )
            logits = torch.stack(logits_k, dim=0)  # [K,C,H,W]
            probs = logits.softmax(1)
            probs_list.append(probs)
            logits_list.append(logits.mean(0))
            if k_style > 1:
                p_mean = probs.mean(0)
                uncertainty_list.append(
                    -(p_mean * p_mean.clamp_min(1e-8).log()).sum(0)
                )
            else:
                uncertainty_list.append(
                    rgb_tokens.new_zeros(hr.shape[-2:])
                )
            hr_feats.append(hr_mean / k_style)

            # Training-only auxiliary branch: decode the shared feature alone
            # through the same U-Net/head weights so it cannot be bypassed.
            if self.training:
                shared_grid = rgb_tokens.new_zeros(
                    (self.d + self.num_classes, gy, gx)
                )
                shared_grid[:, coords[:, 0], coords[:, 1]] = torch.cat(
                    [dec_I_k[i, 0][valid], proto_probs_k[i, 0][valid]],
                    dim=-1,
                ).transpose(0, 1)
                shared_crop = shared_grid[:, y0:y1, x0:x1].unsqueeze(0)
                shared_hr = self.style_unet(
                    shared_crop, e1, e2, e4, z_style[i:i + 1, 0:1]
                )
                shared_logits_list.append(
                    self.img_head(
                        shared_hr.reshape(
                            1, self.c_hr, *shared_hr.shape[-2:]
                        )
                    )[0]
                )
            boxes.append([y0, x0, y1 - y0, x1 - x0])

        out_h = max(x.shape[-2] for x in logits_list)
        out_w = max(x.shape[-1] for x in logits_list)
        img_logits = rgb_tokens.new_zeros(
            (b, self.num_classes, out_h, out_w)
        )
        img_probs_mc = rgb_tokens.new_zeros(
            (b, k_style, self.num_classes, out_h, out_w)
        )
        img_uncertainty = rgb_tokens.new_zeros((b, 1, out_h, out_w))
        for i, x in enumerate(logits_list):
            img_probs_mc[i, :, :, : x.shape[-2], : x.shape[-1]] = (
                probs_list[i][:, :, : x.shape[-2], : x.shape[-1]]
            )
            img_logits[i, :, : x.shape[-2], : x.shape[-1]] = x
            img_uncertainty[
                i, 0, : x.shape[-2], : x.shape[-1]
            ] = uncertainty_list[i]
        shared_img_logits = None
        if self.training:
            shared_img_logits = rgb_tokens.new_zeros(
                (b, self.num_classes, out_h, out_w)
            )
            for i, x in enumerate(shared_logits_list):
                shared_img_logits[i, :, : x.shape[-2], : x.shape[-1]] = x
        roi_boxes = torch.as_tensor(boxes, dtype=torch.long,
                                    device=rgb_tokens.device)

        pt_logits = []
        pt_uncertainty = []
        shared_pt_logits = []
        if point_feat is not None:
            for i in range(b):
                pf = point_feat[i]
                if pf.shape[-1] == 0:
                    pt_logits.append(
                        rgb_tokens.new_zeros((1, 0, self.num_classes))
                    )
                    pt_uncertainty.append(rgb_tokens.new_zeros((1, 0)))
                    continue
                x_point = self.pt_point_norm(
                    self.pt_proj(pf.transpose(1, 2))
                )                                              # [1,N,d]
                if point_geom is not None:
                    x_point = x_point + self.pt_geom_proj(
                        point_geom[i].to(
                            device=x_point.device, dtype=x_point.dtype
                        )
                    )
                tok = point_token[i].to(torch.long)
                hr_feat = hr_feats[i] if i < len(hr_feats) else None
                base = x_point
                if hr_feat is not None and point_uv is not None:
                    uv = point_uv[i].to(
                        device=rgb_tokens.device, dtype=torch.float32
                    ).reshape(-1, 2)
                    box = boxes[i]
                    off_x = box[1] * self.patch_size
                    off_y = box[0] * self.patch_size
                    h_roi = hr_feat.shape[-2]
                    w_roi = hr_feat.shape[-1]
                    norm_x = 2.0 * (uv[:, 0] - off_x) / max(w_roi, 1) - 1.0
                    norm_y = 2.0 * (uv[:, 1] - off_y) / max(h_roi, 1) - 1.0
                    grid = torch.stack([norm_x, norm_y], dim=-1).view(
                        1, -1, 1, 2
                    )
                    gate = torch.sigmoid(
                        self.hr_pt_gate(hr_feat.mean(dim=(2, 3)))
                    ).view(1, self.c_hr, 1, 1)
                    hr_for_pt = (
                        gate * hr_feat + (1.0 - gate) * hr_feat.detach()
                    )
                    sampled = F.grid_sample(
                        hr_for_pt, grid, mode="bilinear",
                        padding_mode="border", align_corners=False,
                    )
                    sampled = sampled.squeeze(-1).transpose(1, 2)
                    base = base + self.img_to_pt(sampled)

                logits_ks = []
                for kk in range(k_style):
                    F_P_point = F_P_k[i, kk].index_select(0, tok).unsqueeze(0)
                    feat = base
                    if self.pt_use_fused:
                        feat = feat + self.gamma_pt * self.pt_fused_norm(
                            F_P_point
                        )
                    if point_xyz is not None:
                        feat = self.pt_fp(
                            point_xyz[i],
                            feat,
                            valid=point_valid[i].unsqueeze(0)
                            if point_valid is not None else None,
                        )
                    logits_ks.append(self.pt_head(feat))
                if k_style > 1:
                    stacked = torch.stack(logits_ks, dim=0)
                    probs = stacked.softmax(-1)
                    p_mean = probs.mean(0)
                    pt_logits.append(stacked.mean(0))
                    pt_uncertainty.append(
                        -(p_mean * p_mean.clamp_min(1e-8).log()).sum(-1)
                    )
                else:
                    pt_logits.append(logits_ks[0])
                    pt_uncertainty.append(
                        logits_ks[0].new_zeros(logits_ks[0].shape[:2])
                    )

                if self.training:
                    shared_feat = dec_P_k[i, 0].index_select(
                        0, tok
                    ).unsqueeze(0)
                    if point_xyz is not None:
                        shared_feat = self.pt_fp(
                            point_xyz[i],
                            shared_feat,
                            valid=point_valid[i].unsqueeze(0)
                            if point_valid is not None else None,
                        )
                    shared_pt_logits.append(self.pt_head(shared_feat))

        return {
            "img_logits": img_logits,
            "img_probs_mc": img_probs_mc,
            "img_uncertainty": img_uncertainty,
            "roi_boxes": roi_boxes,
            "z_style": z_style,
            "mu_prior": style_out["mu_prior"],
            "logvar_prior": style_out["logvar_prior"],
            "mu_post": style_out["mu_post"],
            "logvar_post": style_out["logvar_post"],
            "mu_style_prior": style_out["mu_prior"],
            "logvar_style_prior": style_out["logvar_prior"],
            "mu_style_post": style_out["mu_post"],
            "logvar_style_post": style_out["logvar_post"],
            "proto_probs": proto_probs,
            "proto_mu": vae_out["proto_mu"],
            "proto_var": vae_out["proto_var"],
            "pt_uncertainty": pt_uncertainty,
            "pt_logits": pt_logits,
            "S_I": S_I,
            "P_I": P_I,
            "S_P": S_P,
            "mu_I": mu_I,
            "Sigma_I": Sigma_I,
            "mu_P": mu_P,
            "varsigma_P": varsigma_P,
            "T_I": T_I,
            "T_P": T_P,
            "alpha_I": alpha_I,
            "alpha_P": alpha_P_eff,
            "mu": mu,
            "Sigma": Sigma,
            "h": h,
            "g_I": g_I,
            "rec_I": vae_out["rec_I"],
            "rec_P": vae_out["rec_P"],
            "s_hat": s_hat,
            "s_P": s_P,
            "r_P": None,
            "token_mask": token_mask,
            "has_point_ctx": has_point_ctx,
            "has_point": has_point,
            "priv_gate_I": g_I_mean,
            "priv_norm_I": P_I_norm,
            "shared_img_logits": shared_img_logits,
            "shared_pt_logits": shared_pt_logits if self.training else None,
        }
