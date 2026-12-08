"""Losses for unsupervised masked cross-modal reconstruction."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(window: int, sigma: float, channels: int,
                     device, dtype):
    coords = torch.arange(window, device=device, dtype=dtype) - window // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(channels, 1, window, window)
    return kernel


def ssim_loss(pred: torch.Tensor, target: torch.Tensor,
              weight: torch.Tensor, window: int = 11,
              sigma: float = 1.5) -> torch.Tensor:
    """Masked SSIM loss for ``[B,C,H,W]`` tensors."""
    c = pred.shape[1]
    h, w = pred.shape[-2:]
    window = min(int(window), h if h % 2 else h - 1, w if w % 2 else w - 1)
    window = max(3, window)
    kernel = _gaussian_window(window, sigma, c, pred.device, pred.dtype)
    pad = window // 2
    mu_x = F.conv2d(pred, kernel, groups=c, padding=pad)
    mu_y = F.conv2d(target, kernel, groups=c, padding=pad)
    sigma_x = F.conv2d(pred * pred, kernel, groups=c, padding=pad) - mu_x ** 2
    sigma_y = F.conv2d(target * target, kernel, groups=c, padding=pad) - mu_y ** 2
    sigma_xy = F.conv2d(pred * target, kernel, groups=c, padding=pad) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = (
        (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    ) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    ).clamp_min(1e-8)
    w = weight.expand_as(ssim)
    return ((1.0 - ssim) * w).sum() / w.sum().clamp_min(1e-6)


class UnsupervisedReconstructionLoss(nn.Module):
    def __init__(
        self, w_rgb: float = 1.0, w_depth: float = 1.0,
        w_ssim: float = 0.5, w_feat: float = 0.1,
        w_quality: float = 0.1, w_kl: float = 0.001,
        block_weight: float = 2.0,
    ):
        super().__init__()
        self.w_rgb = float(w_rgb)
        self.w_depth = float(w_depth)
        self.w_ssim = float(w_ssim)
        self.w_feat = float(w_feat)
        self.w_quality = float(w_quality)
        self.w_kl = float(w_kl)
        self.block_weight = float(block_weight)

    def forward(self, out: dict, batch: dict) -> dict:
        rgb_rec = out["rgb_rec_mean"].float()
        depth_rec = out["depth_rec_mean"].float()
        rgb_t = batch["rgb_target"].float()
        depth_t = batch["depth_target"].float()
        fg = batch["fg_mask"].float()
        depth_v = batch["depth_valid"].float()
        block = batch["block_mask"].float()
        boost = 1.0 + (self.block_weight - 1.0) * block
        w_rgb = fg * boost
        w_depth = depth_v * boost

        l_rgb = ((rgb_rec - rgb_t).abs() * w_rgb).sum() / w_rgb.sum().clamp_min(1e-6)
        l_ssim = ssim_loss(rgb_rec, rgb_t, w_rgb)
        l_depth = ((depth_rec - depth_t).abs() * w_depth).sum() / w_depth.sum().clamp_min(1e-6)

        feat_rec = out.get("feat_target")
        if out.get("feat_rec") is not None and feat_rec is not None:
            fr = out["feat_rec"].float()
            ft = feat_rec.float()
            cos = 1.0 - F.cosine_similarity(fr, ft, dim=1).unsqueeze(1)
            tm = batch["token_mask"]
            gy, gx = fr.shape[-2:]
            tm = tm.reshape(-1, 1, gy, gx).to(cos.dtype)
            btm = batch["block_token_mask"].reshape(-1, 1, gy, gx)
            fw = tm * (1.0 + (self.block_weight - 1.0) * btm.to(cos.dtype))
            l_feat = (cos * fw).sum() / fw.sum().clamp_min(1e-6)
        else:
            l_feat = out["feat_rec"].sum() * 0.0

        mask = batch["token_mask"].float().unsqueeze(-1)
        l_quality = (
            (out["s_hat"].float() - out["s_P"].float()).pow(2) * mask
        ).sum() / mask.sum().clamp_min(1e-6)
        l_kl = out["kl"]

        total = (
            self.w_rgb * (l_rgb + self.w_ssim * l_ssim)
            + self.w_depth * l_depth
            + self.w_feat * l_feat
            + self.w_quality * l_quality
            + self.w_kl * l_kl
        )
        return {
            "total": total,
            "rgb": l_rgb,
            "depth": l_depth,
            "ssim": l_ssim,
            "feat": l_feat,
            "quality": l_quality,
            "kl": l_kl,
        }