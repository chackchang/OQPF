"""OQ-PF fusion block for M3DM-aligned patch features.

M3DM's PFA produces:
    rgb_patch: [B, N, 768]    (N = 56 * 56, stride 4 over 224 input)
    pt_patch:  [B, N, 1152]   (point features interpolated to the same grid)
    point_patch_idx: [B, N_pts]  patch index for every point

This block replaces M3DM's FeatureFusionBlock + DLF:
    shared/private heads -> shared VAE -> gPoE -> private gated residual -> masks
No memory bank, no DLF.

The point mask head receives the fused patch feature upsampled back onto the
original points (`grid_sample`) plus the per-point PFA feature, rather than a
patch-constant gather.

Only the *predicted* quality ``s_hat`` from the point VAE's quality head enters
the fusion. It is predicted from the projected point feature ``x_pt`` (not from
the shared feature), sets the point variance
``varsigma_P = softplus(a*s_hat+b)``, and is the extra input of the point gate. The observed badness ``s_P`` (computed by
`oqpf.quality` from the native patch points) is passed through unchanged and is
consumed only by ``L_quality``. It does not affect the forward computation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from oqpf.vae import SharedPrivateVAE


def mlp(cin: int, cout: int, hidden: int | None = None) -> nn.Sequential:
    hidden = hidden or cout
    return nn.Sequential(
        nn.Linear(cin, hidden),
        nn.GELU(),
        nn.Linear(hidden, cout),
    )


try:  # optional CUDA kNN; already a backbone dependency
    from knn_cuda import KNN as _KNN_CUDA
except ImportError:  # pragma: no cover - CPU-only test environments
    _KNN_CUDA = None

_KNN_CACHE: dict[int, object] = {}


def _knn_indices(
    xyz: torch.Tensor, query: torch.Tensor, k: int
) -> torch.Tensor:
    """k nearest neighbours of ``query`` among ``xyz``.

    ``xyz``: [B,N,3], ``query``: [B,M,3] -> [B,M,k] long indices.
    """
    k = min(k, xyz.shape[1])
    if _KNN_CUDA is not None and xyz.is_cuda:
        knn = _KNN_CACHE.get(k)
        if knn is None:
            knn = _KNN_CUDA(k=k, transpose_mode=True)
            _KNN_CACHE[k] = knn
        _, idx = knn(xyz.contiguous(), query.contiguous())
        return idx
    # torch fallback; the caller chunks the query set.
    dist = torch.cdist(query, xyz)
    return dist.topk(k, dim=-1, largest=False).indices


def _as_conv_mask(
    mask: torch.Tensor | None,
    b: int,
    h: int,
    w: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalise a validity mask to ``[B,1,H,W]`` float."""
    if mask is None:
        return torch.ones(b, 1, h, w, device=device, dtype=dtype)
    m = mask.to(device=device)
    if m.dim() == 3:
        m = m.unsqueeze(1)
    if m.shape[-2:] != (h, w):
        m = F.interpolate(m.float(), size=(h, w), mode="nearest")
    return (m > 0.5).to(dtype)


def masked_batch_norm(
    x: torch.Tensor, mask: torch.Tensor, bn: nn.BatchNorm2d
) -> torch.Tensor:
    """BatchNorm whose statistics only use valid (``mask == 1``) positions."""
    dims = (0, 2, 3)
    denom = mask.sum(dim=dims, keepdim=True).clamp_min(1.0)
    mean = (x * mask).sum(dim=dims, keepdim=True) / denom
    var = (((x - mean) ** 2) * mask).sum(dim=dims, keepdim=True) / denom

    use_batch_stats = bn.training or not bn.track_running_stats
    if use_batch_stats:
        if bn.training and bn.track_running_stats:
            with torch.no_grad():
                if bn.num_batches_tracked is not None:
                    bn.num_batches_tracked += 1
                momentum = bn.momentum
                if momentum is None:
                    momentum = 1.0 / float(max(int(bn.num_batches_tracked), 1))
                bn.running_mean.mul_(1 - momentum).add_(
                    mean.detach().flatten() * momentum
                )
                bn.running_var.mul_(1 - momentum).add_(
                    var.detach().flatten() * momentum
                )
        y = (x - mean) / torch.sqrt(var + bn.eps)
    else:
        y = (x - bn.running_mean.view(1, -1, 1, 1)) / torch.sqrt(
            bn.running_var.view(1, -1, 1, 1) + bn.eps
        )
    if bn.affine:
        y = y * bn.weight.view(1, -1, 1, 1) + bn.bias.view(1, -1, 1, 1)
    return y


class MaskedConv2d(nn.Module):
    """Partial convolution: valid outputs only depend on valid inputs.

    ``y = conv(x * m) * (K*K / count_valid) + bias`` and the mask is propagated
    (a position becomes valid if its window contains at least one valid input).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.kernel_size
        area = float(k * k)
        pooled = F.avg_pool2d(mask, k, self.stride, self.padding)
        count = pooled * area
        y = self.conv(x * mask)
        y = y * (area / count.clamp_min(1e-6))
        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1, 1)
        new_mask = (pooled > 0).to(mask.dtype)
        return y, new_mask


class ResidualBlock2d(nn.Module):
    """Two masked 3x3 convolutions with a masked-BN residual connection."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = MaskedConv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = MaskedConv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_valid = x * mask
        y, m1 = self.conv1(x_valid, mask)
        y = self.act(masked_batch_norm(y, m1, self.bn1))
        y, m2 = self.conv2(y, m1)
        y = masked_batch_norm(y, m2, self.bn2)
        return self.act(x_valid + y), m2


class MaskedConvBlock(nn.Module):
    """3x3 masked conv + masked BN + ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = MaskedConv2d(
            in_channels, out_channels, 3, padding=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y, m = self.conv(x, mask)
        return self.act(masked_batch_norm(y, m, self.bn)), m


class MaskedStem(nn.Module):
    """1x1 masked projection + masked residual block (replaces img_stem)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = MaskedConv2d(channels, channels // 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels // 2)
        self.res = ResidualBlock2d(channels // 2)
        self.act = nn.ReLU(inplace=True)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y, m = self.conv(x, mask)
        y = self.act(masked_batch_norm(y, m, self.bn))
        return self.res(y, m)


class PointFeaturePropagation(nn.Module):
    """kNN inverse-distance aggregation for per-point features.

    Chunked over query points so a dense cloud does not materialise an
    ``[N, k, C]`` tensor at once.
    """

    def __init__(
        self,
        channels: int,
        k: int = 8,
        hidden: int | None = None,
        chunk: int = 2048,
    ):
        super().__init__()
        self.k = k
        self.chunk = chunk
        hidden = hidden or channels
        self.mlp = nn.Sequential(
            nn.Linear(2 * channels, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )

    def forward(
        self,
        xyz: torch.Tensor,
        feat: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, c = feat.shape
        k = min(self.k, n)
        if k <= 0:
            return feat

        if valid is not None:
            valid = valid.reshape(b, n).bool()

        outs = []
        for start in range(0, n, self.chunk):
            stop = min(start + self.chunk, n)
            q = xyz[:, start:stop]
            m = q.shape[1]
            idx = _knn_indices(xyz, q, k)  # [B,m,k]

            idx_feat = idx.unsqueeze(-1).expand(-1, -1, -1, c)
            neigh = feat.gather(
                1, idx_feat.reshape(b, m * k, c)
            ).reshape(b, m, k, c)

            idx_xyz = idx.unsqueeze(-1).expand(-1, -1, -1, 3)
            neigh_xyz = xyz.gather(
                1, idx_xyz.reshape(b, m * k, 3)
            ).reshape(b, m, k, 3)

            d2 = (neigh_xyz - q.unsqueeze(2)).pow(2).sum(-1).clamp_min(0.0)
            w = 1.0 / (d2.sqrt() + 1e-6)
            if valid is not None:
                # Invalid points may not act as neighbours of a valid point.
                idx_valid = valid.gather(1, idx.reshape(b, m * k)).reshape(
                    b, m, k
                )
                w = w * idx_valid.to(w.dtype)
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-6)
            agg = (neigh * w.unsqueeze(-1)).sum(2)

            outs.append(self.mlp(torch.cat([feat[:, start:stop], agg], dim=-1)))
        return torch.cat(outs, dim=1)


class OQPFFusionBlock(nn.Module):
    def __init__(
        self,
        rgb_dim: int = 768,
        pt_dim: int = 1152,
        d: int = 256,
        latent: int = 128,
        num_classes: int = 4,
        use_gate: bool = True,
        vae_hidden: int = 128,
        pt_knn: int = 8,
    ):
        super().__init__()
        self.d = d
        self.latent = latent
        self.num_classes = num_classes
        self.use_gate = use_gate

        # modality projections to a common width
        self.rgb_proj = nn.Linear(rgb_dim, d)
        self.pt_proj = nn.Linear(pt_dim, d)

        # shared / private heads
        self.shared_rgb = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU())
        self.private_rgb = nn.Linear(d, d)
        self.shared_pt = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU())
        self.private_pt = nn.Linear(d, d)

        # Per-modality shared-feature VAE: encoder -> posterior -> decoder.
        # Returns mu_I/Sigma_I, mu_P/varsigma_P, s_hat, and the reconstructions.
        self.vae = SharedPrivateVAE(dim=d, latent=latent, hidden=vae_hidden)

        # optional gPoE expert gate
        self.gate_rgb = nn.Sequential(
            nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1)
        )
        # The point gate sees the predicted quality s_hat, not the observed s_P.
        self.gate_pt = nn.Sequential(
            nn.Linear(d + 1, d // 2), nn.GELU(), nn.Linear(d // 2, 1)
        )

        # decoders and private gates
        self.dec_rgb = mlp(latent, d)
        self.dec_pt = mlp(latent, d)
        self.priv_gate_rgb = nn.Sequential(
            nn.Linear(latent + d, d // 2), nn.GELU(), nn.Linear(d // 2, d)
        )
        self.priv_gate_pt = nn.Sequential(
            nn.Linear(latent + d, d // 2), nn.GELU(), nn.Linear(d // 2, d)
        )

        # image mask head: lightweight FCN decoder at the patch grid, with a
        # residual block and two upsampling refinement stages (56 -> 224).
        # Every layer is mask-aware so an invalid patch cannot leak into the
        # valid boundary through the 3x3 receptive field or the BatchNorm stats.
        self.img_stem = MaskedStem(d)
        self.img_up1 = MaskedConvBlock(d // 2, d // 4)
        self.img_up2 = MaskedConvBlock(d // 4, d // 4)
        self.img_out = nn.Conv2d(d // 4, num_classes, 1)

        # point mask head: kNN local aggregation, then a per-point MLP on top
        # of the (upsampled) fused patch feature and the per-point PFA feature.
        self.pt_fp = PointFeaturePropagation(2 * d, k=pt_knn, hidden=d)
        self.pt_head = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, num_classes),
        )

    def forward(
        self,
        rgb_patch: torch.Tensor,
        pt_patch: torch.Tensor,
        point_patch_idx: torch.Tensor,
        h4: int = 56,
        w4: int = 56,
        img_size: int = 224,
        quality: torch.Tensor | None = None,
        point_feat: torch.Tensor | None = None,
        point_grid: torch.Tensor | None = None,
        point_xyz: torch.Tensor | None = None,
        sample: bool = True,
        patch_valid: torch.Tensor | None = None,
        point_valid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, n, _ = rgb_patch.shape

        x_rgb = self.rgb_proj(rgb_patch)  # [B, N, d]
        x_pt = self.pt_proj(pt_patch)  # [B, N, d]

        S_I = self.shared_rgb(x_rgb)
        P_I = self.private_rgb(x_rgb)
        S_P = self.shared_pt(x_pt)
        P_P = self.private_pt(x_pt)

        # Per-modality shared VAE. Quality is predicted from x_pt inside the
        # point VAE, not from the shared feature.
        vae_out = self.vae(S_I, S_P, x_pt)
        mu_I, Sigma_I = vae_out["mu_I"], vae_out["Sigma_I"]
        mu_P, varsigma_P = vae_out["mu_P"], vae_out["varsigma_P"]
        s_hat = vae_out["s_hat"]

        # Observed badness: passthrough for the losses only.
        if quality is None:
            # Occupancy fallback for random-tensor checks.
            occ = (pt_patch.abs().sum(-1, keepdim=True) > 0).float()
            s_P = 1.0 - occ  # [B, N, 1], higher = worse
        else:
            s_P = quality

        # gPoE
        T_I = 1.0 / Sigma_I.clamp(min=1e-6)  # [B, N, m]
        T_P = 1.0 / varsigma_P.clamp(min=1e-6)  # [B, N, 1]
        if self.use_gate:
            alpha_I = torch.sigmoid(self.gate_rgb(S_I))  # [B, N, 1]
            alpha_P = torch.sigmoid(
                self.gate_pt(torch.cat([S_P, s_hat], dim=-1))
            )
        else:
            alpha_I = torch.ones_like(varsigma_P)
            alpha_P = torch.ones_like(varsigma_P)

        Lambda = alpha_I * T_I + alpha_P * T_P
        mu = (alpha_I * T_I * mu_I + alpha_P * T_P * mu_P) / Lambda
        Sigma = 1.0 / Lambda
        if sample:
            h = mu + Sigma.sqrt() * torch.randn_like(Sigma)
        else:
            h = mu

        # private gated residual
        g_I = torch.sigmoid(self.priv_gate_rgb(torch.cat([h, P_I], dim=-1)))
        g_P = torch.sigmoid(self.priv_gate_pt(torch.cat([h, P_P], dim=-1)))
        F_I = self.dec_rgb(h) + g_I * P_I
        F_P = self.dec_pt(h) + g_P * P_P

        # image mask: mask-aware FCN decoder with two upsampling stages.
        feat = F_I.transpose(1, 2).reshape(b, self.d, h4, w4)
        masked = patch_valid is not None
        m_patch = _as_conv_mask(
            patch_valid, b, h4, w4, feat.device, feat.dtype
        )
        m = m_patch
        feat, m = self.img_stem(feat, m)
        if h4 * 2 < img_size:
            feat = F.interpolate(
                feat, scale_factor=2, mode="bilinear", align_corners=False
            )
            m = F.interpolate(m, scale_factor=2, mode="nearest")
            feat, m = self.img_up1(feat, m)
        feat = F.interpolate(
            feat, size=(img_size, img_size), mode="bilinear", align_corners=False
        )
        m = F.interpolate(m, size=(img_size, img_size), mode="nearest")
        feat, m = self.img_up2(feat, m)
        img_logits = self.img_out(feat)

        # point mask.
        if point_feat is not None and point_grid is not None:
            # Per-point path: upsample the fused patch feature onto the
            # original points and pair it with the per-point PFA feature.
            x_point = self.pt_proj(point_feat.transpose(1, 2))  # [B,N,d]
            F_P_2d = F_P.transpose(1, 2).reshape(b, self.d, h4, w4)
            if masked:
                # Partial (mask-normalised) sampling: a point only reads the
                # valid patches, never the zeroed ones at the ROI boundary.
                num = F.grid_sample(
                    F_P_2d * m_patch,
                    point_grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )
                den = F.grid_sample(
                    m_patch,
                    point_grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )
                F_P_point = (
                    (num / den.clamp_min(1e-6))
                    .squeeze(-1)
                    .transpose(1, 2)
                    .contiguous()
                )
            else:
                F_P_point = F.grid_sample(
                    F_P_2d,
                    point_grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                ).squeeze(-1).transpose(1, 2).contiguous()  # [B,N,d]
            feat = torch.cat([F_P_point, x_point], dim=-1)  # [B,N,2d]
            if point_xyz is not None:
                feat = self.pt_fp(point_xyz, feat, valid=point_valid)
            pt_logits = self.pt_head(feat)
        else:
            # Fallback for random-tensor checks: patch-constant features.
            idx = point_patch_idx[..., None].expand(-1, -1, self.d)
            F_P_point = F_P.gather(1, idx)
            P_point = x_pt.gather(1, idx)
            pt_logits = self.pt_head(torch.cat([F_P_point, P_point], dim=-1))

        # feature reconstruction from the VAE posterior means
        rec_I = vae_out["rec_I"]
        rec_P = vae_out["rec_P"]

        return {
            "img_logits": img_logits,
            "pt_logits": pt_logits,
            "S_I": S_I,
            "P_I": P_I,
            "S_P": S_P,
            "P_P": P_P,
            "mu_I": mu_I,
            "Sigma_I": Sigma_I,
            "mu_P": mu_P,
            "varsigma_P": varsigma_P,
            "T_I": T_I,
            "T_P": T_P,
            "alpha_I": alpha_I,
            "alpha_P": alpha_P,
            "mu": mu,
            "Sigma": Sigma,
            "h": h,
            "rec_I": rec_I,
            "rec_P": rec_P,
            "s_P": s_P,
            "s_hat": s_hat,
        }
