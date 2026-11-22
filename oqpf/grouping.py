"""Label filtering, union masks and token dropping.

This module only builds and applies masks; the attention itself lives in the
backbones:

* training  -- point patches with ``label >= 1`` and image patches that carry a
  manual annotation define the per-modality masks;
* inference -- the point cloud is segmented with a height threshold and the
  image with a YOLO ROI model (both supplied by the caller);
* the two modalities are combined with a **union** rule at patch level: a cell
  enters both encoders if either modality selects it, so neither modality loses
  a boundary cell.  The per-modality masks are still returned for the losses;
* image and point tokens that share the same grid cell are one group.  The
  ``28x28`` grid matches the DINO ViT-B/8 token grid, so the index is the group
  id and the coordinate correspondence is exact.

Token dropping is performed by the callers: ``backbones.forward_rgb_features``
keeps CLS + union image tokens only, and ``M3DMAdapter`` passes only union
points to Point-MAE/Point-BERT.  The pretrained global self-attention then
performs the modality-internal interaction; there is no post-hoc local
attention module in this file.

The SDK that maps 3D points to image pixels is not available yet; see
``oqpf.sdk_bridge`` for the reserved interface.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Label -> patch masks
# --------------------------------------------------------------------------- #


def _as_b1hw(mask: torch.Tensor, image_size: int) -> torch.Tensor:
    """Normalise a mask to ``[B, 1, S, S]`` bool and resize to ``image_size``."""
    if mask.dim() == 2:          # [S, S]
        mask = mask.unsqueeze(0).unsqueeze(1)
    elif mask.dim() == 3:        # [B, S, S]
        mask = mask.unsqueeze(1)
    elif mask.dim() == 4:        # [B, 1, H, W]
        pass
    else:
        raise ValueError(f"mask must be 2D/3D/4D, got shape {tuple(mask.shape)}")

    mask = mask.bool()
    if mask.shape[-2:] != (image_size, image_size):
        mask = (
            F.interpolate(
                mask.float(), size=(image_size, image_size), mode="nearest"
            )
            > 0.5
        )
    return mask


def _dense_to_patch(mask_224: torch.Tensor, grid: int, stride: int) -> torch.Tensor:
    """``[B,1,S,S]`` -> ``[B,1,grid,grid]`` (a patch is kept if any pixel is set)."""
    return F.max_pool2d(mask_224.float(), kernel_size=stride, stride=stride) > 0


def build_patch_masks(
    *,
    label: Optional[torch.Tensor] = None,
    img_ann: Optional[torch.Tensor] = None,
    pt_ann: Optional[torch.Tensor] = None,
    image_size: int = 224,
    grid: int = 56,
    mode: str = "train",
) -> Dict[str, torch.Tensor]:
    """Build image / point / union masks at patch resolution.

    Parameters
    ----------
    label:
        Integer label map ``[B, S, S]`` or ``[B, 1, S, S]``.  Class ids come
        from ``configs/classes.yaml``: ``0`` is background and any id ``>0``
        is a foreground class.
    img_ann, pt_ann:
        Optional modality-specific annotation masks.  They take precedence over
        ``label`` and are the hook for the YOLO / height-threshold inference
        masks.  Any non-zero value is treated as "annotated".
    mode:
        ``"train"`` (default) or ``"infer"``.  In training both masks fall back
        to ``label >= 1``; in inference they must be supplied explicitly (the
        YOLO / height masks).
    """
    if image_size % grid != 0:
        raise ValueError(
            f"image_size ({image_size}) must be divisible by grid ({grid})"
        )
    stride = image_size // grid

    label_b = None
    if label is not None:
        label_b = _as_b1hw((label >= 1), image_size)

    # Normalise any caller-supplied mask in *both* modes; max_pool2d on an
    # unbatched [H,W] tensor would otherwise silently produce a 3D mask.
    if img_ann is not None:
        img_ann = _as_b1hw(img_ann, image_size)
    if pt_ann is not None:
        pt_ann = _as_b1hw(pt_ann, image_size)

    if mode == "train":
        if img_ann is None:
            img_ann = label_b
        if pt_ann is None:
            pt_ann = label_b

    # Fallbacks: if one modality is missing, mirror the other; if both are
    # missing (dry-run / random tensors) keep every patch.  The union rule
    # guarantees that a patch selected by either modality is packed.
    if img_ann is None and pt_ann is None:
        device = label.device if label is not None else torch.device("cpu")
        img_ann = torch.ones(
            1, 1, image_size, image_size, dtype=torch.bool, device=device
        )
        pt_ann = img_ann.clone()
    elif img_ann is None:
        img_ann = pt_ann
    elif pt_ann is None:
        pt_ann = img_ann

    img_patch = _dense_to_patch(img_ann, grid, stride)
    pt_patch = _dense_to_patch(pt_ann, grid, stride)
    union_patch = img_patch | pt_patch
    union_224 = img_ann | pt_ann

    group_idx = union_patch.flatten(1).bool()
    group_counts = group_idx.sum(dim=1)

    return {
        "img_mask_224": img_ann,
        "pt_mask_224": pt_ann,
        "union_mask_224": union_224,
        "img_patch": img_patch,
        "pt_patch": pt_patch,
        "union_patch": union_patch,
        "group_idx": group_idx,
        "group_counts": group_counts,
    }


def apply_patch_mask(patch: torch.Tensor, valid_patch: torch.Tensor) -> torch.Tensor:
    """Zero patch features that are outside the union mask.

    ``patch`` is ``[B, N, C]`` and ``valid_patch`` is ``[B, 1, G, G]`` or
    ``[B, N]``.
    """
    if valid_patch.dim() >= 3:
        # [B,1,G,G] / [B,G,G] -> [B,G*G]
        valid_patch = valid_patch.reshape(valid_patch.shape[0], -1)
    return patch * valid_patch.unsqueeze(-1).to(patch.dtype)

# --------------------------------------------------------------------------- #
# Inference-only bead masks
# --------------------------------------------------------------------------- #


def _fit_plane_ransac(
    points, iters: int = 100, thresh: float = 0.5, seed: int = 0
):
    """Robust plane fit.  Returns ``(unit_normal, d)`` with ``n.p + d = 0``."""
    import numpy as np

    n_pts = points.shape[0]
    if n_pts < 3:
        return None
    rng = np.random.default_rng(seed)
    best_inliers = -1
    best = None
    for _ in range(iters):
        idx = rng.choice(n_pts, 3, replace=False)
        p0, p1, p2 = points[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal = normal / norm
        d = -float(normal @ p0)
        dist = np.abs(points @ normal + d)
        inliers = int((dist < thresh).sum())
        if inliers > best_inliers:
            best_inliers = inliers
            best = (normal, d)
    return best


def _binary_close(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    if kernel_size <= 1:
        return mask
    x = mask.float().reshape(1, 1, *mask.shape)
    pad = kernel_size // 2
    x = F.max_pool2d(x, kernel_size, 1, pad)          # dilate
    x = -F.max_pool2d(-x, kernel_size, 1, pad)        # erode
    return (x.reshape(mask.shape) > 0.5) if mask.dtype == torch.bool else x


def height_bead_mask(
    organized_pc: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    height_thresh: float = 1.5,
    plane_thresh: float = 0.5,
    ransac_iters: int = 100,
    close_kernel: int = 3,
    seed: int = 0,
) -> torch.Tensor:
    """Inference point-cloud bead mask from height above the base plane.

    ``organized_pc``: ``[B, 3, H, W]`` (mm).  Returns ``[B, 1, H, W]`` bool.
    Points whose height above the fitted plate plane exceeds ``height_thresh``
    are marked as bead candidates.  This is the point-side ROI used in
    inference; the image-side ROI comes from YOLO (see
    :class:`YoloBeadMaskProvider`).
    """
    import numpy as np

    if organized_pc.dim() != 4 or organized_pc.shape[1] != 3:
        raise ValueError("organized_pc must be [B,3,H,W]")

    b, _, h, w = organized_pc.shape
    xyz = organized_pc.permute(0, 2, 3, 1).reshape(b, h * w, 3)
    if valid is None:
        # All-zero is the placeholder for an empty organized cell; a point with
        # one coordinate equal to zero is still a real point.
        valid = torch.any(xyz != 0, dim=-1)
    else:
        valid = valid.reshape(b, h * w).bool()

    masks = []
    for i in range(b):
        pts = xyz[i][valid[i]].detach().cpu().numpy()
        mask_flat = np.zeros(h * w, dtype=bool)
        if pts.shape[0] >= 3:
            sample = pts
            if pts.shape[0] > 20000:
                rng = np.random.default_rng(seed)
                sample = pts[rng.choice(pts.shape[0], 20000, replace=False)]
            plane = _fit_plane_ransac(
                sample, iters=ransac_iters, thresh=plane_thresh, seed=seed
            )
            if plane is not None:
                normal, d = plane
                dist = np.abs(pts @ normal + d)
                # valid indices are already in the compact point order
                sub = dist > height_thresh
                idx = valid[i].cpu().numpy().nonzero()[0]
                mask_flat[idx[sub]] = True
        mask = torch.from_numpy(mask_flat.reshape(h, w))
        mask = _binary_close(mask, close_kernel).bool()
        masks.append(mask)
    return torch.stack(masks, dim=0).unsqueeze(1)


class YoloBeadMaskProvider:
    """Reserved adapter for the image-side YOLO bead ROI.

    Train the YOLO segmentation model separately and implement ``__call__`` to
    return a ``[B,1,H,W]`` bool mask.  Until then the inference code falls back
    to the point-cloud height mask (the union rule then keeps every point-side
    bead patch, which is the required behaviour).
    """

    def __init__(self, weights: Optional[str] = None, device: str = "cuda", conf: float = 0.25):
        self.weights = weights
        self.device = device
        self.conf = conf

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "YOLO bead-ROI provider is not configured. Implement "
            "YoloBeadMaskProvider.__call__ for your trained YOLO segmentation "
            "model (input: [B,3,H,W] RGB in [0,1]; output: [B,1,H,W] bool)."
        )
