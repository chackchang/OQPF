"""Sparse native-resolution adapter for OQ-PF.

Takes the dataset's native 8x8 patches + sparse points and produces:

    rgb_tokens   [B,N,768]    DINO tokens at RoI patch coordinates
    pt_tokens    [B,N,1152]   point features aggregated into the same tokens
    token_has_point [B,N]     at least one point in the token
    quality      [B,N,3/1]    observed r_P / s_P on native patch points
    point_*      per-sample lists for the point segmentation head

No image resizing and no dense organized point map are involved.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from oqpf.pfa import PatchFeatureExtractor
from oqpf.point_ops import _knn_indices
from oqpf.pointnet2_utils import interpolating_points
from oqpf.quality import observation_quality_from_points

logger = logging.getLogger(__name__)


def point_geometry(
    xyz: torch.Tensor,
    k_micro: int = 8,
    k_macro: int = 128,
) -> torch.Tensor:
    """Per-point 10-d multi-scale geometry descriptor.

    ``[xyz, xyz - mean(k=8 NN), xyz - mean(k=128 NN),
    z - mean_z(k=128 NN)]``. ``xyz`` is the adapter-normalised coordinate;
    all three residual blocks are local and therefore invariant to global
    translation and workpiece tilt.
    """
    n = xyz.shape[0]
    if n == 0:
        return xyz.new_zeros((0, 10))
    k_macro = min(int(k_macro), n)
    k_micro = min(int(k_micro), k_macro)
    xyz_b = xyz.unsqueeze(0)                                  # [1,N,3]
    idx = _knn_indices(xyz_b, xyz_b, k_macro)                 # [1,N,k_macro]
    neigh = xyz_b.gather(
        1, idx.reshape(1, -1, 1).expand(1, -1, 3)
    ).reshape(1, n, k_macro, 3)
    micro = neigh[:, :, :k_micro].mean(dim=2)[0]              # [N,3]
    macro = neigh.mean(dim=2)[0]                              # [N,3]
    depth = xyz[:, 2:3] - macro[:, 2:3]                       # [N,1]
    return torch.cat([xyz, xyz - micro, xyz - macro, depth], dim=-1)


class NativeAdapter(nn.Module):
    def __init__(
        self,
        features: PatchFeatureExtractor,
        patch_size: int = 8,
        grid_size: tuple[int, int] = (512, 390),
        native_hw: tuple[int, int] = (4096, 3120),
        quality_radius: int = 1,
        point_norm: str = "pca_fixed",
        point_scale: list[float] | tuple[float, ...] | None = None,
    ):
        super().__init__()
        self.features = features
        self.patch_size = int(patch_size)
        self.grid_size = (int(grid_size[0]), int(grid_size[1]))
        self.native_hw = (int(native_hw[0]), int(native_hw[1]))
        self.quality_radius = int(quality_radius)
        self.point_norm = str(point_norm)
        self.point_scale = (
            [50.0, 50.0, 5.0] if point_scale is None
            else [float(v) for v in point_scale]
        )
        if len(self.point_scale) != 3:
            raise ValueError("point_scale must contain three values")
        self.group_size = int(
            getattr(features.backbone.xyz_backbone, "group_size", 128)
        )
        # Mean + max pooling of per-point features, projected back to 1152-d.
        self.pt_pool_proj = nn.Sequential(
            nn.Linear(1152 * 2, 1152),
            nn.LayerNorm(1152),
            nn.GELU(),
            nn.Linear(1152, 1152),
        )

    def _normalize_points(self, xyz: torch.Tensor) -> torch.Tensor:
        """Normalize the RoI cloud before Point-MAE.

        Raw scan coordinates are hundreds of millimetres and ``z`` only spans
        a few millimetres, so the pretrained Point-MAE sees a nearly flat plate
        and a badly scaled positional embedding.  ``axis`` normalization keeps
        the local height/depression signal instead of shrinking it by the XY
        extent.
        """
        if self.point_norm == "none":
            return xyz
        center = xyz.mean(dim=0, keepdim=True)
        centered = xyz - center
        if self.point_norm == "unit":
            scale = centered.norm(dim=1).max().clamp_min(1e-3)
            return centered / scale
        if self.point_norm == "axis":
            std = centered.std(dim=0, unbiased=False).clamp_min(1e-3)
            return centered / (2.0 * std)
        if self.point_norm == "iso_fixed":
            return centered / max(self.point_scale[0], 1e-3)
        if self.point_norm == "pca_fixed":
            scale = torch.as_tensor(
                self.point_scale, device=xyz.device, dtype=xyz.dtype
            )
            try:
                if (
                    centered.shape[0] < 3
                    or not bool(torch.isfinite(centered).all())
                ):
                    raise ValueError("degenerate point cloud")
                _, _, vh = torch.linalg.svd(centered, full_matrices=False)
                if float(torch.linalg.det(vh).detach()) < 0.0:
                    vh = vh.clone()
                    vh[-1] = -vh[-1]
                aligned = centered @ vh.transpose(0, 1)
                out = aligned / scale.clamp_min(1e-3)
                if not bool(torch.isfinite(out).all()):
                    raise ValueError("non-finite PCA normalization")
                return out
            except Exception:
                return centered / max(self.point_scale[0], 1e-3)
        raise ValueError(f"unknown point_norm: {self.point_norm}")

    @staticmethod
    def _pool_tokens(
        src: torch.Tensor,
        tok: torch.Tensor,
        counts: torch.Tensor,
        n: int,
    ) -> torch.Tensor:
        """Mean + max pooling of per-point ``src [1,P,C]`` by ``tok``.

        Returns ``[1,N,2C]``; tokens without points stay zero.
        """
        c = src.shape[-1]
        agg_mean = src.new_zeros((1, n, c))
        agg_mean.index_add_(1, tok, src)
        agg_mean = agg_mean / counts.clamp_min(1.0).view(1, n, 1)
        agg_max = src.new_zeros((1, n, c))
        if src.shape[1]:
            index = tok.view(1, -1, 1).expand(1, -1, c)
            agg_max.scatter_reduce_(
                1, index, src, reduce="amax", include_self=False
            )
        return torch.cat([agg_mean, agg_max], dim=-1)

    def forward(
        self,
        rgb_patches: torch.Tensor,
        patch_coords: torch.Tensor,
        token_mask: torch.Tensor,
        points: list[torch.Tensor],
        point_uv: list[torch.Tensor],
        point_token: list[torch.Tensor],
        point_labels: list[torch.Tensor],
        point_valid: list[torch.Tensor],
        img_token_valid: torch.Tensor | None = None,
        pt_token_valid: torch.Tensor | None = None,
        points_per_pixel: torch.Tensor | None = None,
    ) -> dict:
        device = rgb_patches.device
        b, n = rgb_patches.shape[:2]
        with torch.no_grad():
            rgb_tokens = self.features.backbone.forward_rgb_tokens(
                rgb_patches,
                patch_coords,
                token_mask=token_mask,
                grid_size=self.grid_size,
            )

        pt_tokens = rgb_tokens.new_zeros((b, n, 1152))
        pt_geom_tokens = rgb_tokens.new_zeros((b, n, 20))
        token_has_point = torch.zeros((b, n), dtype=torch.bool, device=device)
        r_p = rgb_tokens.new_zeros((b, n, 3))
        s_p = rgb_tokens.new_zeros((b, n, 1))
        point_feat_list = []
        point_xyz_list = []
        point_geom_list = []
        point_token_list = []

        hw = float(self.native_hw[0] * self.native_hw[1])
        if points_per_pixel is not None:
            nominal = points_per_pixel.reshape(-1).to(device, dtype=torch.float32)
        else:
            nominal = None
        for i in range(b):
            xyz_raw = points[i].to(device, dtype=torch.float32).reshape(-1, 3)
            tok = point_token[i].to(device, dtype=torch.long).reshape(-1)
            uv = point_uv[i].to(device, dtype=torch.float64).reshape(-1, 2)
            npts = xyz_raw.shape[0]
            xyz = self._normalize_points(xyz_raw)
            if self.training:
                scale_jitter = xyz.new_empty(3)
                scale_jitter[:2].uniform_(0.75, 1.35)
                scale_jitter[2].uniform_(0.60, 1.50)
                xyz = xyz * scale_jitter + torch.randn_like(xyz) * 0.005
            geom = point_geometry(xyz)                    # [P,10]
            point_geom_list.append(geom.unsqueeze(0))     # [1,P,10]

            counts = torch.bincount(tok, minlength=n).to(pt_tokens.dtype)
            has_pt = counts > 0
            token_has_point[i] = has_pt
            has_pt_f = has_pt.view(1, n, 1).to(pt_tokens.dtype)
            geom_pooled = self._pool_tokens(
                geom.unsqueeze(0), tok, counts, n
            )                                              # [1,N,20]
            pt_geom_tokens[i] = geom_pooled[0] * has_pt_f[0]

            if npts < self.group_size:
                logger.warning(
                    "sample %d has %d RoI points < group_size=%d; point branch "
                    "is skipped for this sample", i, npts, self.group_size,
                )
                point_feat_list.append(
                    rgb_tokens.new_zeros((1, 1152, 0))
                )
                point_xyz_list.append(
                    rgb_tokens.new_zeros((1, 0, 3))
                )
                point_token_list.append(tok)
                continue

            xyz_b = xyz.transpose(0, 1).unsqueeze(0)      # [1,3,N]
            if int(getattr(self.features, "finetune_point_blocks", 0)) > 0:
                feat_maps, center, _, _ = self.features.backbone.xyz_backbone(xyz_b)
                per_point = interpolating_points(
                    xyz_b, center.permute(0, 2, 1), feat_maps
                )                                              # [1,1152,N]
            else:
                with torch.no_grad():
                    feat_maps, center, _, _ = self.features.backbone.xyz_backbone(xyz_b)
                    per_point = interpolating_points(
                        xyz_b, center.permute(0, 2, 1), feat_maps
                    )
            point_feat_list.append(per_point)
            point_xyz_list.append(xyz_b.transpose(1, 2).contiguous())
            point_token_list.append(tok)

            src = per_point.transpose(1, 2)               # [1,P,1152]
            pooled = self.pt_pool_proj(
                self._pool_tokens(src, tok, counts, n)
            )
            pt_tokens[i] = pooled[0] * has_pt_f[0]

            u = uv[:, 0].floor().to(torch.long)
            v = uv[:, 1].floor().to(torch.long)
            nominal_value = (
                float(nominal[i]) if nominal is not None
                else npts / max(hw, 1.0)
            )
            r = self.quality_radius
            if r > 0:
                gy, gx = self.grid_size
                side = (2 * r + 1) * self.patch_size
                coords_b = patch_coords[i].to(device, dtype=torch.long)
                lookup = torch.full(
                    (gy * gx,), -1, dtype=torch.long, device=device
                )
                lookup[coords_b[:, 0] * gx + coords_b[:, 1]] = torch.arange(
                    n, device=device
                )
                point_idx, target_idx, local_idx = [], [], []
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        ty = coords_b[tok, 0] + dy
                        tx = coords_b[tok, 1] + dx
                        inb = (ty >= 0) & (ty < gy) & (tx >= 0) & (tx < gx)
                        key = ty.clamp(0, gy - 1) * gx + tx.clamp(0, gx - 1)
                        target = lookup[key]
                        valid = inb & (target >= 0)
                        if not bool(valid.any()):
                            continue
                        pi = valid.nonzero(as_tuple=False).squeeze(1)
                        ti = target[pi]
                        top_y = (coords_b[ti, 0] - r) * self.patch_size
                        top_x = (coords_b[ti, 1] - r) * self.patch_size
                        ly = v[pi] - top_y
                        lx = u[pi] - top_x
                        inside = (
                            (ly >= 0) & (ly < side)
                            & (lx >= 0) & (lx < side)
                        )
                        if not bool(inside.any()):
                            continue
                        point_idx.append(pi[inside])
                        target_idx.append(ti[inside])
                        local_idx.append(ly[inside] * side + lx[inside])
                if point_idx:
                    qual = observation_quality_from_points(
                        xyz_raw[torch.cat(point_idx)],
                        torch.cat(target_idx),
                        torch.cat(local_idx),
                        num_patches=n,
                        patch_area=side * side,
                        nominal_per_patch=nominal_value,
                    )
                    r_p[i] = qual["r_P"][0].to(device)
                    s_p[i] = qual["s_P"][0].to(device)
                else:
                    r_p[i, :, 1] = 1.0
                    r_p[i, :, 2] = 1.0
                    s_p[i, :, 0] = 2.0
            else:
                local = (v % self.patch_size) * self.patch_size + (
                    u % self.patch_size
                )
                qual = observation_quality_from_points(
                    xyz_raw,
                    tok,
                    local,
                    num_patches=n,
                    patch_area=self.patch_size * self.patch_size,
                    nominal_per_patch=nominal_value,
                )
                r_p[i] = qual["r_P"][0].to(device)
                s_p[i] = qual["s_P"][0].to(device)

        return {
            "rgb_tokens": rgb_tokens,
            "pt_tokens": pt_tokens,
            "rgb_patches": rgb_patches,
            "pt_geom_tokens": pt_geom_tokens,
            "token_mask": token_mask,
            "patch_coords": patch_coords,
            "grid_size": self.grid_size,
            "token_has_point": token_has_point,
            "img_token_valid": img_token_valid,
            "pt_token_valid": pt_token_valid,
            "r_P": r_p,
            "s_P": s_p,
            "point_feat": point_feat_list,
            "point_xyz": point_xyz_list,
            "point_geom": point_geom_list,
            "point_uv": point_uv,
            "point_token": point_token_list,
            "point_labels": point_labels,
            "point_valid": point_valid,
        }
