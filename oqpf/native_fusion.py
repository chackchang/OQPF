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

from oqpf.point_ops import PointFeaturePropagation, _knn_indices, mlp
from oqpf.local_mix import SparseLocalMix
from oqpf.vae import SharedPrivateVAE


class TokenOQPFFusionBlock(nn.Module):
    def __init__(
        self,
        rgb_dim: int = 768,
        pt_dim: int = 1152,
        d: int = 256,
        latent: int = 128,
        num_classes: int = 4,
        use_gate: bool = False,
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
        point_private: bool = True,
        pt_to_img: bool = False,
    ):
        super().__init__()
        self.d = d
        self.latent = latent
        self.num_classes = num_classes
        self.use_gate = use_gate
        self.patch_size = int(patch_size)
        self.point_private = bool(point_private)
        self.pt_to_img_enabled = bool(pt_to_img)

        self.rgb_proj = nn.Linear(rgb_dim, d)
        self.pt_proj = nn.Linear(pt_dim, d)

        self.shared_rgb = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU())
        # Private streams are LayerNorm-ed to the same scale as the shared
        # streams; otherwise their norm grows unchecked (13 -> 50) and the
        # gated residual dominates the shared decoder.
        self.private_rgb = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))
        self.shared_pt = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU())
        # Experiment B: the point-private stream is redundant (zero ablation
        # impact despite high energy), so it can be removed entirely.
        self.private_pt = (
            nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))
            if self.point_private else None
        )
        # The private stream has no KL constraint; dropout keeps it from
        # memorising train-only appearance/geometry.
        self.priv_drop = nn.Dropout(p=0.15)

        self.vae = SharedPrivateVAE(dim=d, latent=latent, hidden=vae_hidden)

        self.gate_rgb = nn.Sequential(
            nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1)
        )
        self.gate_pt = nn.Sequential(
            nn.Linear(d + 1, d // 2), nn.GELU(), nn.Linear(d // 2, 1)
        )

        self.dec_rgb = mlp(latent, d)
        self.dec_pt = mlp(latent, d)
        self.priv_gate_rgb = nn.Sequential(
            nn.Linear(latent + d, d // 2), nn.GELU(), nn.Linear(d // 2, d)
        )
        self.priv_gate_pt = (
            nn.Sequential(
                nn.Linear(latent + d, d // 2), nn.GELU(), nn.Linear(d // 2, d)
            )
            if self.point_private else None
        )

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

        out_pixels = self.patch_size * self.patch_size
        self.c_hr = 32
        # 2D ROI decoder: scatter valid tokens back to the patch grid, crop the
        # ROI bbox, mix neighbouring patches, then PixelShuffle x8.  The
        # pre-classification high-resolution map is also used by the point head.
        groups = 8 if d % 8 == 0 else 1
        self.img_decoder = nn.Sequential(
            nn.Conv2d(d, d, 3, padding=1),
            nn.GroupNorm(groups, d),
            nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1),
            nn.GroupNorm(groups, d),
            nn.GELU(),
            nn.Conv2d(d, self.c_hr * out_pixels, 3, padding=1),
        )
        self.pixel_shuffle = nn.PixelShuffle(self.patch_size)
        self.img_head = nn.Conv2d(self.c_hr, num_classes, 3, padding=1)
        # 3D -> 2D symmetric feedback (experiment E2): point features are
        # projected to c_hr, scattered onto a 2x2 sub-grid per token, hole
        # smoothed and bilinearly upsampled to the high-res image grid.
        if self.pt_to_img_enabled:
            self.pt_to_img = nn.Sequential(
                nn.Linear(d, self.c_hr),
                nn.LayerNorm(self.c_hr),
                nn.GELU(),
            )
            self.pt_img_gate = nn.Sequential(
                nn.Linear(self.c_hr, self.c_hr // 2),
                nn.GELU(),
                nn.Linear(self.c_hr // 2, self.c_hr),
            )
            with torch.no_grad():
                self.pt_img_gate[-1].weight.zero_()
                self.pt_img_gate[-1].bias.fill_(-4.0)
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
        # Local geometry: [xyz, xyz - mean(k-NN xyz)] gives the point head
        # direct access to local height/concavity instead of forcing it to
        # recover those from the 1152-d PFA embedding.
        self.pt_geom_proj = nn.Sequential(
            nn.Linear(6, d),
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

    @torch.no_grad()
    def _local_geometry(
        self, xyz: torch.Tensor, k: int = 16, chunk: int = 2048
    ) -> torch.Tensor:
        """Return ``[xyz, xyz - local_mean_xyz]`` for every point.

        The k-NN query set is chunked so a 32k-point ROI never materialises an
        ``[N, N]`` distance matrix.  Coordinates are already normalised by the
        adapter, so the delta is a local shape descriptor rather than an
        absolute world-space offset.
        """
        b, n, _ = xyz.shape
        k = min(k, n)
        if k <= 0:
            return xyz
        deltas = []
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            q = xyz[:, start:stop]
            m = q.shape[1]
            idx = _knn_indices(xyz, q, k)                  # [B,m,k]
            idx_xyz = idx.unsqueeze(-1).expand(-1, -1, -1, 3)
            neigh = xyz.gather(
                1, idx_xyz.reshape(b, m * k, 3)
            ).reshape(b, m, k, 3)
            deltas.append(q - neigh.mean(dim=2))
        delta = torch.cat(deltas, dim=1)
        return torch.cat([xyz, delta], dim=-1)

    def _point_inputs(self, pf, point_xyz, cache, idx):
        """Per-point PFA + geometry features, cached across image/point loops."""
        if idx in cache:
            return cache[idx]
        x_point = self.pt_point_norm(self.pt_proj(pf.transpose(1, 2)))
        if point_xyz is not None:
            x_point = x_point + self.pt_geom_proj(
                self._local_geometry(point_xyz[idx])
            )
        if self.pt_to_img_enabled:
            cache[idx] = x_point
        return x_point

    def _project_point_map(self, feat, uv, box, h2, w2, out_h, out_w):
        """Scatter point features onto a 2x2-per-token grid and upsample."""
        c = self.c_hr
        dev = feat.device
        p = self.patch_size
        y0, x0, bh, bw = box
        xs = (uv[:, 0] - x0 * p) / 4.0
        ys = (uv[:, 1] - y0 * p) / 4.0
        inside = (xs >= 0) & (xs <= w2 - 1) & (ys >= 0) & (ys <= h2 - 1)
        if not bool(inside.any()):
            return feat.new_zeros((1, c, out_h, out_w))
        xs = xs[inside]; ys = ys[inside]; feat = feat[:, inside]
        xi = xs.round().long().clamp(0, w2 - 1)
        yi = ys.round().long().clamp(0, h2 - 1)
        flat = yi * w2 + xi
        src = self.pt_to_img(feat)[0].transpose(0, 1).unsqueeze(0)  # [1,c,P]
        acc = src.new_zeros((1, c, h2 * w2))
        acc.scatter_add_(2, flat.view(1, 1, -1).expand(1, c, -1), src)
        cnt = src.new_zeros((1, 1, h2 * w2))
        cnt.scatter_add_(2, flat.view(1, 1, -1),
                         src.new_ones((1, 1, flat.numel())))
        acc = F.avg_pool2d(acc.view(1, c, h2, w2), 3, stride=1, padding=1)
        cnt = F.avg_pool2d(cnt.view(1, 1, h2, w2), 3, stride=1, padding=1)
        m = acc / cnt.clamp_min(1e-6)
        return F.interpolate(m, size=(out_h, out_w), mode="bilinear",
                             align_corners=False)

    def forward(
        self,
        rgb_tokens: torch.Tensor,       # [B,N,768]
        pt_tokens: torch.Tensor,        # [B,N,1152]
        patch_coords: torch.Tensor,     # [B,N,2]
        token_mask: torch.Tensor,       # [B,N]
        token_has_point: torch.Tensor,  # [B,N]
        grid_size: tuple[int, int],
        quality: torch.Tensor | None = None,  # [B,N,1]
        point_feat: list | None = None,
        point_xyz: list | None = None,
        point_uv: list | None = None,
        point_token: list | None = None,
        point_valid: list | None = None,
        sample: bool = True,
    ) -> dict:
        b, n, _ = rgb_tokens.shape
        token_mask = token_mask.bool()
        has_point = token_has_point.bool()

        x_rgb = self.rgb_proj(rgb_tokens)
        if self.local_rgb is not None:
            x_rgb, _ = self.local_rgb(
                x_rgb, patch_coords, token_mask, grid_size
            )

        x_pt = self.pt_proj(pt_tokens) * has_point.unsqueeze(-1).to(pt_tokens.dtype)
        if self.local_pt is not None:
            x_pt, has_point_ctx = self.local_pt(
                x_pt, patch_coords, token_mask, grid_size, own_valid=has_point
            )
        else:
            has_point_ctx = has_point

        S_I = self.shared_rgb(x_rgb)
        P_I = self.priv_drop(self.private_rgb(x_rgb))
        S_P = self.shared_pt(x_pt)
        if self.point_private:
            P_P = self.priv_drop(self.private_pt(x_pt))
        else:
            P_P = torch.zeros_like(x_pt)

        vae_out = self.vae(S_I, S_P, x_pt)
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
        if self.use_gate:
            alpha_I = torch.sigmoid(self.gate_rgb(S_I))
            alpha_P = torch.sigmoid(
                self.gate_pt(torch.cat([S_P, s_hat], dim=-1))
            )
            alpha_I = torch.where(
                ctx.bool(), alpha_I, torch.ones_like(alpha_I)
            )
            alpha_P_eff = alpha_P * ctx
        else:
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
        if self.point_private:
            g_P = torch.sigmoid(
                self.priv_gate_pt(torch.cat([h, P_P], dim=-1))
            )
        else:
            g_P = torch.zeros_like(P_P)

        # Private-branch diagnostics are training-only; inference skips them.
        if self.training:
            if bool(token_mask.any()):
                g_I_mean = g_I[token_mask].mean().detach()
                P_I_norm = P_I[token_mask].norm(dim=-1).mean().detach()
            else:
                g_I_mean = g_I.new_zeros(())
                P_I_norm = P_I.new_zeros(())
            if bool(has_point_ctx.any()):
                g_P_mean = g_P[has_point_ctx].mean().detach()
                P_P_norm = P_P[has_point_ctx].norm(dim=-1).mean().detach()
            else:
                g_P_mean = g_P.new_zeros(())
                P_P_norm = P_P.new_zeros(())
        else:
            g_I_mean = g_I.new_zeros(())
            P_I_norm = P_I.new_zeros(())
            g_P_mean = g_P.new_zeros(())
            P_P_norm = P_P.new_zeros(())

        dec_I = self.dec_rgb(h)
        dec_P = self.dec_pt(h)
        F_I = dec_I + g_I * P_I
        F_P = dec_P + g_P * P_P

        gy, gx = int(grid_size[0]), int(grid_size[1])
        pt_cache = {}
        boxes = []
        logits_list = []
        shared_logits_list = []
        hr_feats = []
        for i in range(b):
            valid = token_mask[i].bool()
            if not bool(valid.any()):
                boxes.append([0, 0, 1, 1])
                logits_list.append(
                    rgb_tokens.new_zeros(
                        (self.num_classes, self.patch_size, self.patch_size)
                    )
                )
                if self.training:
                    shared_logits_list.append(
                        rgb_tokens.new_zeros(
                            (self.num_classes, self.patch_size, self.patch_size)
                        )
                    )
                hr_feats.append(None)
                continue
            coords = patch_coords[i][valid].to(torch.long)
            y0, x0 = coords[:, 0].min().item(), coords[:, 1].min().item()
            y1 = coords[:, 0].max().item() + 1
            x1 = coords[:, 1].max().item() + 1
            feat_grid = rgb_tokens.new_zeros((self.d, gy, gx))
            feat_grid[:, coords[:, 0], coords[:, 1]] = (
                F_I[i][valid].transpose(0, 1)
            )
            crop = feat_grid[:, y0:y1, x0:x1].unsqueeze(0)
            hr_feat = self.pixel_shuffle(self.img_decoder(crop))
            hr_img_feat = hr_feat
            if (self.pt_to_img_enabled and point_feat is not None
                    and point_uv is not None and point_xyz is not None):
                pf = point_feat[i]
                if pf.shape[-1] > 0:
                    x_point_pt = self._point_inputs(
                        pf, point_xyz, pt_cache, i
                    )
                    uv = point_uv[i].to(
                        device=rgb_tokens.device, dtype=torch.float32
                    ).reshape(-1, 2)
                    pmap = self._project_point_map(
                        x_point_pt.detach(), uv,
                        [y0, x0, y1 - y0, x1 - x0],
                        (y1 - y0) * 2, (x1 - x0) * 2,
                        hr_feat.shape[-2], hr_feat.shape[-1],
                    )
                    gate = torch.sigmoid(
                        self.pt_img_gate(pmap.mean(dim=(2, 3)))
                    ).view(1, self.c_hr, 1, 1)
                    # Image-head only: the point head keeps the base hr_feat
                    # to avoid a trivial self-feedback loop.
                    hr_img_feat = hr_feat + gate * pmap
            logits_list.append(self.img_head(hr_img_feat)[0])
            # Training-only auxiliary branch: decode the shared feature alone
            # through the same decoder/head weights so it cannot be bypassed.
            if self.training:
                shared_grid = rgb_tokens.new_zeros((self.d, gy, gx))
                shared_grid[:, coords[:, 0], coords[:, 1]] = (
                    dec_I[i][valid].transpose(0, 1)
                )
                shared_crop = shared_grid[:, y0:y1, x0:x1].unsqueeze(0)
                shared_hr = self.pixel_shuffle(self.img_decoder(shared_crop))
                shared_logits_list.append(self.img_head(shared_hr)[0])
            boxes.append([y0, x0, y1 - y0, x1 - x0])
            hr_feats.append(hr_feat)

        out_h = max(x.shape[-2] for x in logits_list)
        out_w = max(x.shape[-1] for x in logits_list)
        img_logits = rgb_tokens.new_zeros(
            (b, self.num_classes, out_h, out_w)
        )
        for i, x in enumerate(logits_list):
            img_logits[i, :, : x.shape[-2], : x.shape[-1]] = x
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
        shared_pt_logits = []
        if point_feat is not None:
            for i in range(b):
                pf = point_feat[i]
                if pf.shape[-1] == 0:
                    pt_logits.append(
                        rgb_tokens.new_zeros((1, 0, self.num_classes))
                    )
                    continue
                x_point = self._point_inputs(
                    pf, point_xyz, pt_cache, i
                )                                              # [1,N,d]
                tok = point_token[i].to(torch.long)
                F_P_point = F_P[i].index_select(0, tok).unsqueeze(0)
                # Per-point feature dominates; the gPoE fused token feature is
                # a LayerNorm-ed, small residual.  ``pt_use_fused=False`` is the
                # diagnostic variant that removes F_P entirely.
                feat = x_point
                if self.point_private:
                    feat = feat + P_P[i].index_select(0, tok).unsqueeze(0)
                if self.pt_use_fused:
                    feat = feat + self.gamma_pt * self.pt_fused_norm(F_P_point)
                hr_feat = hr_feats[i] if i < len(hr_feats) else None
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
                    feat = feat + self.img_to_pt(sampled)
                if point_xyz is not None:
                    feat = self.pt_fp(
                        point_xyz[i],
                        feat,
                        valid=point_valid[i].unsqueeze(0)
                        if point_valid is not None else None,
                    )
                pt_logits.append(self.pt_head(feat))
                if self.training:
                    shared_feat = dec_P[i].index_select(0, tok).unsqueeze(0)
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
            "roi_boxes": roi_boxes,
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
            "alpha_P": alpha_P_eff,
            "mu": mu,
            "Sigma": Sigma,
            "h": h,
            "rec_I": vae_out["rec_I"],
            "rec_P": vae_out["rec_P"],
            "s_hat": s_hat,
            "s_P": s_P,
            "r_P": None,
            "token_mask": token_mask,
            "has_point_ctx": has_point_ctx,
            "has_point": has_point,
            "priv_gate_I": g_I_mean,
            "priv_gate_P": g_P_mean,
            "priv_norm_I": P_I_norm,
            "priv_norm_P": P_P_norm,
            "shared_img_logits": shared_img_logits,
            "shared_pt_logits": shared_pt_logits if self.training else None,
        }
