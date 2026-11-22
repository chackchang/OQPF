"""Adapter from M3DM's PFA to the aligned patches used by OQ-PF.

The adapter consumes the dict returned by `oqpf.pfa.PatchFeatureExtractor` and
reproduces the patch extraction of M3DM's `TripleFeatures`:
  rgb ViT features (28x28) -> [28x28] patch tokens
  point features (interpolated to the image plane) -> [28x28] patch tokens
It also returns the point patch index for the point mask head and the local
observation quality `r_P` / `s_P` from `oqpf.quality`. `s_P` is the observed
badness passed to the losses; `r_P` is kept for diagnostics.

Token dropping / grouping
-------------------------
The *union* of the image annotation mask and the point annotation mask defines
the cells that enter the encoders:

* image  -> DINO keeps CLS + union patch tokens only; dropped tokens never take
  part in the global self-attention (`keep_mask` is forwarded to the backbone);
* point  -> only points whose pixel lies in a union cell are passed to
  Point-MAE/Point-BERT; the pretrained transformer then performs the global
  interaction on those points/groups.

The per-modality masks are still returned for the losses: ``img_mask_224`` is
the image annotation, ``pt_mask_224`` the point annotation, and
``union_mask_224`` / ``union_patch`` the union used for grouping.  A patch index
is the group id: the RGB and point tokens at the same cell are paired before the
shared/private decomposition.

It is single-sample, matching the original M3DM data pipeline. For batched
training, loop over samples or write a batched version.

Requires the M3DM environment (CUDA, pointnet2_ops, knn_cuda).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset.mvtec3d_util import organized_pc_to_unorganized_pc
from oqpf.grouping import apply_patch_mask, build_patch_masks
from oqpf.pfa import PatchFeatureExtractor
from oqpf.quality import observation_quality_from_points, organized_pc_patch_points


logger = logging.getLogger(__name__)


class M3DMAdapter(nn.Module):
    def __init__(
        self,
        features: PatchFeatureExtractor,
        image_size: int = 224,
        grid: int = 28,
        stride: int = 8,
    ):
        super().__init__()
        self.features = features
        self.image_size = image_size
        self.grid = grid
        self.stride = stride
        self.average = torch.nn.AvgPool2d(3, stride=1)
        self.resize = torch.nn.AdaptiveAvgPool2d((grid, grid))

    def forward(
        self,
        rgb: torch.Tensor,
        organized_pc: torch.Tensor,
        label: Optional[torch.Tensor] = None,
        img_ann: Optional[torch.Tensor] = None,
        pt_ann: Optional[torch.Tensor] = None,
        mode: str = "train",
    ):
        # rgb: [1, 3, H, W]; organized_pc: [1, 3, H0, W0] at native resolution.
        # PFA needs the model input size, so resize a copy for the backbone;
        # quality is computed on the native points and is never resampled.
        pc_resized = F.interpolate(
            organized_pc,
            size=(self.image_size, self.image_size),
            mode="nearest",
        )
        organized_pc_np = pc_resized.squeeze(0).permute(1, 2, 0).cpu().numpy()
        unorganized_pc = organized_pc_to_unorganized_pc(organized_pc=organized_pc_np)
        # An organized cell is valid if it has at least one non-zero coordinate.
        nonzero_indices = np.nonzero(np.any(unorganized_pc != 0, axis=1))[0]

        # ------------------------------------------------------------------ #
        # Union masks + token dropping
        # ------------------------------------------------------------------ #
        masks = build_patch_masks(
            label=label,
            img_ann=img_ann,
            pt_ann=pt_ann,
            image_size=self.image_size,
            grid=self.grid,
            mode=mode,
        )
        device = rgb.device
        for key in (
            "img_mask_224",
            "pt_mask_224",
            "union_mask_224",
            "img_patch",
            "pt_patch",
            "union_patch",
            "group_idx",
            "group_counts",
        ):
            masks[key] = masks[key].to(device)
        keep_mask = masks["union_patch"]
        if not bool(keep_mask.any()):
            logger.warning(
                "union mask is empty: no image or point annotation for this "
                "sample; the encoders and losses will see no valid cell."
            )

        # Drop point cells outside the union.  The image-only cells still get a
        # point token (possibly zero when no point falls in the cell) so the
        # union pairing rule holds.
        union_flat = masks["union_mask_224"].flatten(1)[0]
        idx_all = torch.as_tensor(nonzero_indices, dtype=torch.long, device=device)
        keep_points = union_flat[idx_all].cpu().numpy()
        dropped_indices = nonzero_indices[keep_points]
        if dropped_indices.size == 0:
            # Degenerate sample (e.g. image-only annotation with no points):
            # keep the original points so Point-MAE has an input; the point
            # loss is masked out by `point_valid` below.
            logger.warning(
                "no points fall in the union mask (image-only annotation?); "
                "falling back to all %d organized points for Point-MAE. "
                "Check the point annotation / SDK alignment.",
                nonzero_indices.size,
            )
            dropped_indices = nonzero_indices
        nonzero_indices = dropped_indices

        xyz = torch.tensor(unorganized_pc[nonzero_indices], dtype=torch.float32)
        xyz = xyz.unsqueeze(0).permute(0, 2, 1).contiguous()

        # Point-MAE/Point-BERT KNN needs at least `group_size` points; fewer
        # than `num_group` only shrinks G (handled by Group.forward).
        point_backbone = getattr(self.features.backbone, "xyz_backbone", None)
        group_size = getattr(point_backbone, "group_size", None)
        num_group = getattr(point_backbone, "num_group", None)
        n_valid = int(xyz.shape[2])
        if group_size is not None and n_valid < int(group_size):
            raise ValueError(
                f"union mask contains only {n_valid} points, but Point-MAE "
                f"needs at least group_size={group_size} for its kNN. Check the "
                "label convention (bead=1, defect=2), the SDK pixel/point "
                "alignment, and that the annotation covers the point cloud."
            )
        if num_group is not None and n_valid < int(num_group):
            logger.warning(
                "union mask has %d points < num_group=%d; FPS will use %d "
                "groups instead of %d.",
                n_valid, num_group, n_valid, num_group,
            )

        # Image: DINO drops everything outside the union before its blocks.
        # Point: Point-MAE/Point-BERT sees only the union points above.
        feats = self.features(rgb, xyz, keep_mask=keep_mask)
        interpolated_pc = feats["interpolated_pc"]

        # RGB patch: [1, 768, 28, 28] -> [1, 3136, 768] (no resampling at 28).
        rgb_patch = feats["rgb_feature_maps"]
        rgb_patch = F.adaptive_avg_pool2d(rgb_patch, (self.grid, self.grid))
        rgb_patch = rgb_patch.flatten(2).transpose(1, 2)

        # Point patch: fill the organized image grid, then pool to grid x grid.
        xyz_patch_full = torch.zeros(
            (1, interpolated_pc.shape[1], self.image_size * self.image_size),
            dtype=interpolated_pc.dtype,
            device=interpolated_pc.device,
        )
        if nonzero_indices.size:
            xyz_patch_full[:, :, nonzero_indices] = interpolated_pc
        xyz_patch_full_2d = xyz_patch_full.view(
            1, interpolated_pc.shape[1], self.image_size, self.image_size
        )
        xyz_patch_full_resized = self.resize(self.average(xyz_patch_full_2d))
        pt_patch = xyz_patch_full_resized.flatten(2).transpose(1, 2)

        # Patches outside the union never enter the fusion block.
        rgb_patch = apply_patch_mask(rgb_patch, keep_mask)
        pt_patch = apply_patch_mask(pt_patch, keep_mask)

        # Point -> patch index on the grid (stride 8 for a 224 input / 28 grid).
        idx = torch.as_tensor(nonzero_indices, dtype=torch.long, device=rgb_patch.device)
        py = idx // self.image_size
        px = idx % self.image_size
        point_patch_idx = (py // self.stride) * self.grid + (px // self.stride)
        point_patch_idx = point_patch_idx.unsqueeze(0)

        # Point-side validity for the loss / kNN aggregation.
        point_valid = masks["pt_mask_224"].flatten(1)[0, idx].unsqueeze(0)

        # Continuous patch-grid coordinate of every point, normalized for
        # F.grid_sample(align_corners=True). Used to upsample the fused
        # patch feature back onto the original points.
        gx = (px.float() + 0.5) / self.stride - 0.5
        gy = (py.float() + 0.5) / self.stride - 0.5
        gx = 2.0 * gx / (self.grid - 1) - 1.0
        gy = 2.0 * gy / (self.grid - 1) - 1.0
        point_grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)

        # Observation quality on the native 3D points of each patch.
        points, quality_patch_idx, local_idx = organized_pc_patch_points(
            organized_pc,
            image_size=self.image_size,
            grid=self.grid,
            stride=self.stride,
        )
        _, native_h, native_w = organized_pc.shape[-3:]
        nominal_per_patch = (native_h * native_w) / float(self.image_size ** 2)
        quality = observation_quality_from_points(
            points,
            quality_patch_idx,
            local_idx,
            num_patches=self.grid * self.grid,
            patch_area=self.stride * self.stride,
            nominal_per_patch=nominal_per_patch,
        )
        out_device = rgb_patch.device
        return {
            "rgb_patch": rgb_patch,
            "pt_patch": pt_patch,
            "point_patch_idx": point_patch_idx,
            "point_idx": idx,
            "point_feat": interpolated_pc,   # [1,1152,N] per-point PFA feature
            "point_grid": point_grid,        # [1,N,1,2] normalized patch-grid coords
            "point_xyz": xyz.transpose(1, 2).contiguous(),  # [1,N,3] for kNN
            "r_P": quality["r_P"].to(out_device),
            "s_P": quality["s_P"].to(out_device),
            # label filtering / grouping
            "img_mask_224": masks["img_mask_224"],
            "pt_mask_224": masks["pt_mask_224"],
            "union_mask_224": masks["union_mask_224"],
            "img_patch": masks["img_patch"],
            "pt_patch_mask": masks["pt_patch"],
            "union_patch": masks["union_patch"],
            "group_idx": masks["group_idx"],
            "group_counts": masks["group_counts"],
            "point_valid": point_valid,
        }
