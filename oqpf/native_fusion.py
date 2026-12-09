"""Quality-guided symmetric dual-stream U-Net for native OQ-PF.

This is the sole model in the repository.  RGB and point-geometry streams are
encoded at 1x/1/2x/1/4x/1/8x, point features are weighted by a quality gate,
and a global style CVAE drives a FiLM-modulated U-Net decoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from oqpf.point_ops import PointFeaturePropagation


def _num_groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class _ResidualEncoderBlock(nn.Module):
    """Two-conv residual block with optional stride-2 channel projection."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, 3, stride=stride, padding=1, bias=False
        )
        self.norm1 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(
            out_ch, out_ch, 3, padding=1, bias=False
        )
        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.skip = (
            nn.Identity()
            if stride == 1 and in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(_num_groups(out_ch), out_ch),
            nn.GELU(),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(_num_groups(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)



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
    def __init__(
        self, in_dim: int, num_classes: int, style_dim: int = 32,
        hidden: int = 128,
    ):
        super().__init__()
        self.style_dim = int(style_dim)
        self.prior_encoder = PriorStyleEncoder(2 * in_dim, style_dim, hidden)
        self.label_encoder = _LabelStyleEncoder(num_classes)
        self.posterior_encoder = PosteriorStyleEncoder(
            2 * in_dim + self.label_encoder.out_dim, style_dim, hidden
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + (0.5 * logvar).exp() * torch.randn_like(mu)

    @staticmethod
    def sample_prior(mu: torch.Tensor, logvar: torch.Tensor, k: int):
        return mu.unsqueeze(1) + (0.5 * logvar).exp().unsqueeze(1) * torch.randn(
            mu.shape[0], int(k), mu.shape[1],
            device=mu.device, dtype=mu.dtype,
        )

    def forward(self, fused: torch.Tensor, roi_labels=None):
        mean = fused.mean(dim=(2, 3))
        maxv = fused.amax(dim=(2, 3))
        prior_in = torch.cat([mean, maxv], dim=-1)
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
        }


class StyleModulatedUNetDecoder(nn.Module):
    def __init__(
        self, c1: int = 32, c2: int = 64, c4: int = 128, c8: int = 256,
        style_dim: int = 32, c_hr: int = 32,
    ):
        super().__init__()
        self.style_dim = int(style_dim)
        self.c_hr = int(c_hr)
        self.in_conv = nn.Conv2d(2 * c8, 128, 1)
        self.up4 = nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.dec4 = _ConvBlock(128 + 2 * c4, 128)
        self.film4 = FiLM(128, style_dim)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = _ConvBlock(64 + 2 * c2, 64)
        self.film2 = FiLM(64, style_dim)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = _ConvBlock(32 + 2 * c1, 32)
        self.film1 = FiLM(32, style_dim)

    def forward(self, f8, f4, f2, f1, z):
        b, _, h, w = f8.shape
        k = z.shape[1]
        f8 = f8.unsqueeze(1).expand(b, k, *f8.shape[1:]).reshape(
            b * k, *f8.shape[1:]
        )
        f4 = f4.unsqueeze(1).expand(b, k, *f4.shape[1:]).reshape(
            b * k, *f4.shape[1:]
        )
        f2 = f2.unsqueeze(1).expand(b, k, *f2.shape[1:]).reshape(
            b * k, *f2.shape[1:]
        )
        f1 = f1.unsqueeze(1).expand(b, k, *f1.shape[1:]).reshape(
            b * k, *f1.shape[1:]
        )
        zf = z.reshape(b * k, self.style_dim)
        x = self.in_conv(f8)
        x = self.up4(x)
        x = F.interpolate(x, size=f4.shape[-2:], mode="bilinear",
                          align_corners=False)
        x = self.film4(self.dec4(torch.cat([x, f4], dim=1)), zf)
        x = self.up2(x)
        x = F.interpolate(x, size=f2.shape[-2:], mode="bilinear",
                          align_corners=False)
        x = self.film2(self.dec2(torch.cat([x, f2], dim=1)), zf)
        x = self.up1(x)
        x = F.interpolate(x, size=f1.shape[-2:], mode="bilinear",
                          align_corners=False)
        x = self.film1(self.dec1(torch.cat([x, f1], dim=1)), zf)
        return x.reshape(b, k, self.c_hr, *x.shape[-2:])


class PointUNetEncoder(nn.Module):
    def __init__(self, in_ch: int = 11, c1: int = 32, c2: int = 64,
                 c4: int = 128, c8: int = 256):
        super().__init__()
        self.e1 = _ResidualEncoderBlock(in_ch, c1, stride=1)
        self.e2 = _ResidualEncoderBlock(c1, c2, stride=2)
        self.e4 = _ResidualEncoderBlock(c2, c4, stride=2)
        self.e8 = _ResidualEncoderBlock(c4, c8, stride=2)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e4 = self.e4(e2)
        e8 = self.e8(e4)
        return e1, e2, e4, e8


class BottleneckASPP(nn.Module):
    def __init__(self, in_ch: int = 512, branch_ch: int = 128):
        super().__init__()
        self.b1 = nn.Conv2d(in_ch, branch_ch, 1)
        self.b2 = nn.Conv2d(
            in_ch, branch_ch, 3, padding=2, dilation=2
        )
        self.b3 = nn.Conv2d(
            in_ch, branch_ch, 3, padding=4, dilation=4
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, branch_ch, 1),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(4 * branch_ch, in_ch, 1),
            nn.GroupNorm(_num_groups(in_ch), in_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        global_branch = F.interpolate(
            self.pool(x), size=size, mode="bilinear", align_corners=False
        )
        out = self.fuse(torch.cat([
            self.b1(x),
            self.b2(x),
            self.b3(x),
            global_branch,
        ], dim=1))
        return x + out


class PureDualUNet(nn.Module):
    def __init__(
        self, rgb_dim: int = 768, pt_dim: int = 1152, num_classes: int = 5,
        patch_size: int = 8, style_dim: int = 32, c1: int = 32,
        c2: int = 64, c4: int = 128, c8: int = 256,
        use_style: bool = False, use_pt_feat: bool = False,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.num_classes = int(num_classes)
        self.style_dim = int(style_dim)
        self.use_style = bool(use_style)
        self.use_pt_feat = bool(use_pt_feat)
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
        self.style_cvae = (
            GlobalBoundaryStyleCVAE(
                2 * c8, num_classes, style_dim=style_dim
            )
            if self.use_style else None
        )
        self.bottleneck_aspp = BottleneckASPP(2 * c8, 128)
        self.decoder = StyleModulatedUNetDecoder(c1, c2, c4, c8, style_dim)
        self.img_head = nn.Conv2d(32, num_classes, 3, padding=1)
        self.quality_head = nn.Sequential(
            nn.Linear(pt_dim + 20, 128), nn.GELU(), nn.Linear(128, 1)
        )
        self.pt_geom_proj = nn.Sequential(
            nn.Linear(10, 64), nn.LayerNorm(64), nn.GELU()
        )
        self.pt_point_proj = (
            nn.Sequential(
                nn.Linear(pt_dim, 256), nn.LayerNorm(256), nn.GELU()
            )
            if self.use_pt_feat else None
        )
        pt_fuse_in = 32 + 64 + (256 if self.use_pt_feat else 0)
        self.pt_fuse = nn.Sequential(
            nn.Linear(pt_fuse_in, 256),
            nn.LayerNorm(256), nn.GELU(),
        )
        self.pt_fp = PointFeaturePropagation(256, k=8, hidden=256)
        self.point_head = nn.Sequential(
            nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, num_classes),
        )

    def quality_gate(self, qmap: torch.Tensor, level: int = 0) -> torch.Tensor:
        """Adaptive gate; hard point mask only at shallow scales."""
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

    def _dense_labels(self, token_labels, coords, y0, x0, y1, x1):
        p = self.patch_size
        h, w = (y1 - y0) * p, (x1 - x0) * p
        dense = token_labels.new_full((h, w), 255)
        rel = coords - coords.new_tensor([y0, x0])
        for k in range(rel.shape[0]):
            ry, rx = int(rel[k, 0]), int(rel[k, 1])
            dense[ry * p:(ry + 1) * p, rx * p:(rx + 1) * p] = token_labels[k]
        return dense

    def forward(
        self, rgb_tokens, pt_tokens, patch_coords, token_mask,
        token_has_point, grid_size, pt_geom_tokens=None, quality=None,
        r_p=None, rgb_patches=None, roi_labels=None, img_labels=None,
        roi_boxes=None, num_samples: int = 4,
        point_feat=None, point_xyz=None, point_geom=None, point_uv=None,
        point_token=None, point_valid=None,
        return_token_features: bool = False,
        return_gate_maps: bool = False,
        modality: str = "full",
    ):
        if modality not in ("full", "image_only", "point_only"):
            raise ValueError(f"unknown modality ablation: {modality}")
        b, n, _ = rgb_tokens.shape
        token_mask = token_mask.bool()
        if r_p is None:
            r_p = rgb_tokens.new_zeros((b, n, 3))
        if quality is None:
            quality = rgb_tokens.new_zeros((b, n, 1))
        device = rgb_tokens.device

        s_hat = self.quality_head(torch.cat(
            [pt_tokens, pt_geom_tokens], dim=-1
        )) if pt_geom_tokens is not None else self.quality_head(
            torch.cat([pt_tokens, pt_tokens.new_zeros((b, n, 20))], dim=-1)
        )

        gy, gx = int(grid_size[0]), int(grid_size[1])
        boxes = []
        logits_list, probs_list, unc_list, hr_list = [], [], [], []
        token_features = []
        gate_maps = []
        style_out = None
        z_style = None

        for i in range(b):
            valid = token_mask[i].bool()
            if not bool(valid.any()):
                token_features.append({})
                continue
            coords = patch_coords[i][valid].long()
            y0, x0 = int(coords[:, 0].min()), int(coords[:, 1].min())
            y1 = int(coords[:, 0].max()) + 1
            x1 = int(coords[:, 1].max()) + 1
            if rgb_patches is None:
                canvas = rgb_tokens.new_zeros(
                    (3, (y1 - y0) * self.patch_size,
                     (x1 - x0) * self.patch_size)
                )
            else:
                canvas = self._rgb_canvas(
                    rgb_patches[i][valid], coords, y0, x0, y1, x1
                )
            if point_geom is not None and point_uv is not None:
                pv = point_valid[i] if point_valid is not None else torch.ones(
                    point_uv[i].shape[0], dtype=torch.bool, device=device
                )
                pt_canvas = self._point_canvas(
                    point_geom[i][0], point_uv[i], pv,
                    y0, x0, y1, x1,
                )
            else:
                pt_canvas = rgb_tokens.new_zeros(
                    (11, (y1 - y0) * self.patch_size,
                     (x1 - x0) * self.patch_size)
                )
            e1, e2, e4, e8 = (
                self.rgb_encoder.e1(canvas.unsqueeze(0)),
                None, None, None,
            )
            e1 = e1[0]
            e2 = self.rgb_encoder.e2(e1.unsqueeze(0))[0]
            e4 = self.rgb_encoder.e4(e2.unsqueeze(0))[0]
            e8 = self.rgb_encoder.e8(e4.unsqueeze(0))[0]
            q1, q2, q4, q8 = (
                self.pt_encoder.e1(pt_canvas.unsqueeze(0))[0],
                None, None, None,
            )
            q2 = self.pt_encoder.e2(q1.unsqueeze(0))[0]
            q4 = self.pt_encoder.e4(q2.unsqueeze(0))[0]
            q8 = self.pt_encoder.e8(q4.unsqueeze(0))[0]

            rgb8 = self._token_grid(
                self.rgb_token_proj(rgb_tokens[i][valid]),
                coords, y0, x0, y1, x1,
            )
            pt8 = self._token_grid(
                self.pt_token_proj(pt_tokens[i][valid]),
                coords, y0, x0, y1, x1,
            )
            if pt_geom_tokens is not None:
                pt8 = pt8 + self._token_grid(
                    self.pt_geom_token_proj(pt_geom_tokens[i][valid]),
                    coords, y0, x0, y1, x1,
                )
            e8 = e8 + rgb8
            q8 = q8 + pt8

            qh = torch.cat([
                r_p[i][valid],
                token_has_point[i][valid].float().unsqueeze(-1),
            ], dim=-1)
            qmap8 = self._token_grid(qh, coords, y0, x0, y1, x1)
            qmap1 = F.interpolate(
                qmap8.unsqueeze(0), size=canvas.shape[-2:],
                mode="nearest",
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
            if modality == "image_only":
                w1 = torch.zeros_like(w1)
                w2 = torch.zeros_like(w2)
                w4 = torch.zeros_like(w4)
                w8 = torch.zeros_like(w8)
            elif modality == "point_only":
                e1 = torch.zeros_like(e1)
                e2 = torch.zeros_like(e2)
                e4 = torch.zeros_like(e4)
                e8 = torch.zeros_like(e8)
            if return_gate_maps:
                gate_maps.append(w1)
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
            if return_token_features:
                rel = coords - coords.new_tensor([y0, x0])
                token_features.append({
                    "image": e8[:, rel[:, 0], rel[:, 1]].transpose(0, 1),
                    "point": q8[:, rel[:, 0], rel[:, 1]].transpose(0, 1),
                    "fused": f8[:, rel[:, 0], rel[:, 1]].transpose(0, 1),
                })

            if self.use_style:
                style_labels = roi_labels
                if style_labels is None and img_labels is not None:
                    style_labels = self._dense_labels(
                        img_labels[i][valid], coords, y0, x0, y1, x1
                    ).unsqueeze(0)
                style = self.style_cvae(
                    f8.unsqueeze(0),
                    roi_labels=style_labels if self.training else None,
                )
                if style_out is None:
                    style_out = style
                if self.training and style["mu_post"] is not None:
                    if torch.rand(1).item() < 0.5:
                        z = self.style_cvae.reparameterize(
                            style["mu_post"], style["logvar_post"]
                        ).unsqueeze(1)
                    else:
                        z = self.style_cvae.reparameterize(
                            style["mu_prior"], style["logvar_prior"]
                        ).unsqueeze(1)
                else:
                    k = max(1, int(num_samples))
                    if k <= 1:
                        z = style["mu_prior"].unsqueeze(1)
                    else:
                        z = self.style_cvae.sample_prior(
                            style["mu_prior"], style["logvar_prior"], k
                        )
            else:
                z = f8.new_zeros((1, 1, self.style_dim))
            hr = self.decoder(
                f8.unsqueeze(0), f4.unsqueeze(0), f2.unsqueeze(0),
                f1.unsqueeze(0), z,
            )
            logits = self.img_head(hr.reshape(
                -1, 32, *hr.shape[-2:]
            )).reshape(hr.shape[0], hr.shape[1], self.num_classes,
                       *hr.shape[-2:])
            logits = logits[0]  # [K,C,H,W]
            probs = logits.softmax(1)
            logits_list.append(logits.mean(0))
            probs_list.append(probs)
            unc_list.append(
                -(probs.mean(0) * probs.mean(0).clamp_min(1e-8).log()
                  ).sum(0) if probs.shape[0] > 1
                else logits.new_zeros(logits.shape[-2:])
            )
            hr_list.append(hr[0])
            boxes.append([y0, x0, y1 - y0, x1 - x0])
            if z_style is None:
                z_style = z

        out_h = max(x.shape[-2] for x in logits_list)
        out_w = max(x.shape[-1] for x in logits_list)
        img_logits = rgb_tokens.new_zeros((b, self.num_classes, out_h, out_w))
        k_mc = 1 if (self.training or not self.use_style) else int(num_samples)
        img_probs_mc = rgb_tokens.new_zeros(
            (b, k_mc, self.num_classes, out_h, out_w)
        )
        img_uncertainty = rgb_tokens.new_zeros((b, 1, out_h, out_w))
        boxes_t = torch.as_tensor(boxes, dtype=torch.long, device=device)
        for i, x in enumerate(logits_list):
            img_logits[i, :, : x.shape[-2], : x.shape[-1]] = x
            img_probs_mc[i, :, :, : x.shape[-2], : x.shape[-1]] = (
                probs_list[i][:, :, : x.shape[-2], : x.shape[-1]]
            )
            img_uncertainty[i, 0, : x.shape[-2], : x.shape[-1]] = unc_list[i]

        pt_logits, pt_uncertainty = [], []
        k_style = img_probs_mc.shape[1]
        if point_uv is not None and point_geom is not None:
            for i in range(b):
                uv = point_uv[i].to(device=device, dtype=torch.float32)
                geom = point_geom[i][0].to(device=device, dtype=torch.float32)
                if uv.shape[0] == 0:
                    pt_logits.append(rgb_tokens.new_zeros((1, 0, self.num_classes)))
                    pt_uncertainty.append(rgb_tokens.new_zeros((1, 0)))
                    continue
                box = boxes[i]
                off_x, off_y = box[1] * self.patch_size, box[0] * self.patch_size
                h_roi, w_roi = hr_list[i].shape[-2:]
                norm_x = 2.0 * (uv[:, 0] - off_x) / max(w_roi, 1) - 1.0
                norm_y = 2.0 * (uv[:, 1] - off_y) / max(h_roi, 1) - 1.0
                grid = torch.stack([norm_x, norm_y], dim=-1).view(1, -1, 1, 2)
                point_logits = []
                pt_feat = None
                if self.use_pt_feat and point_feat is not None:
                    pt_feat = self.pt_point_proj(
                        point_feat[i][0].transpose(0, 1)
                    )
                geom_feat = self.pt_geom_proj(geom)
                for kk in range(k_style):
                    hr = hr_list[i][kk]
                    sampled = F.grid_sample(
                        hr.unsqueeze(0), grid, mode="bilinear",
                        padding_mode="border", align_corners=False,
                    ).squeeze(-1).transpose(1, 2)[0]
                    if self.use_pt_feat:
                        pt_feat_i = (
                            sampled.new_zeros((sampled.shape[0], 256))
                            if pt_feat is None else pt_feat
                        )
                        fused = torch.cat(
                            [sampled, pt_feat_i, geom_feat], dim=-1
                        )
                    else:
                        fused = torch.cat([sampled, geom_feat], dim=-1)
                    feat = self.pt_fuse(fused)
                    if point_xyz is not None:
                        feat = self.pt_fp(
                            point_xyz[i],
                            feat.unsqueeze(0),
                            valid=point_valid[i].unsqueeze(0)
                            if point_valid is not None else None,
                        )[0]
                    point_logits.append(self.point_head(feat).unsqueeze(0))
                stacked = torch.stack(point_logits, dim=0)
                pt_logits.append(stacked.mean(0))
                p_mean = stacked.softmax(-1).mean(0)
                pt_uncertainty.append(
                    -(p_mean * p_mean.clamp_min(1e-8).log()).sum(-1)
                    if k_style > 1 else stacked.new_zeros(stacked.shape[:2])
                )

        return {
            "img_logits": img_logits,
            "img_probs_mc": img_probs_mc,
            "img_uncertainty": img_uncertainty,
            "token_features": token_features if return_token_features else None,
            "roi_gates": gate_maps if return_gate_maps else None,
            "roi_boxes": boxes_t,
            "z_style": z_style,
            "mu_style_prior": style_out["mu_prior"] if style_out else None,
            "logvar_style_prior": style_out["logvar_prior"] if style_out else None,
            "mu_style_post": style_out["mu_post"] if style_out else None,
            "logvar_style_post": style_out["logvar_post"] if style_out else None,
            "pt_logits": pt_logits,
            "pt_uncertainty": pt_uncertainty,
            "s_hat": s_hat,
            "s_P": quality,
            "has_point_ctx": token_has_point,
            "token_mask": token_mask,
        }
