"""Native-resolution 8x8 patch grid and RoI helpers.

All coordinates are in the original RGB frame:

    patch_size p = 8
    Gx = W // p, Gy = H // p
    patch (gy, gx) covers pixels [gy*p:(gy+1)*p, gx*p:(gx+1)*p]

The functions here are shared by ``utils/tools/build_aligned_sample.py`` and the
native dataset so the two cannot drift apart.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def fit_base_plane(
    points: np.ndarray, iters: int = 100, thresh: float = 0.5, seed: int = 0
):
    """Robust plate-plane fit.  Returns ``(unit_normal, d)`` or ``None``."""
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


def patch_grid_shape(height: int, width: int, patch_size: int = 8) -> tuple[int, int]:
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"image size {height}x{width} is not divisible by patch_size "
            f"{patch_size}"
        )
    return height // patch_size, width // patch_size


def split_dilate(dilate: float, patch_size: int = 8) -> tuple[int, int]:
    """Split a (possibly fractional) RoI dilation into patches and pixels.

    ``dilate=2``   -> 2 whole patch rings, 0 extra pixels (legacy behaviour).
    ``dilate=0.5`` -> 0 whole patch rings, 4 extra pixels of annotation
    expansion, i.e. "half a patch outwards".
    """
    value = max(0.0, float(dilate))
    rings = int(np.floor(value))
    extra_px = int(round((value - rings) * patch_size))
    return rings, extra_px


def dilate_mask_pixels(mask: np.ndarray, px: int) -> np.ndarray:
    """Binary dilation of a pixel mask by ``px`` pixels (ellipse kernel)."""
    if px <= 0:
        return mask.astype(bool)
    import cv2

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * int(px) + 1, 2 * int(px) + 1)
    )
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def dilate_patch_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary dilation on a 2D bool patch mask with a (2r+1)^2 square."""
    if radius <= 0:
        return mask.copy()
    out = mask.copy()
    h, w = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            ys0, ys1 = max(0, dy), min(h, h + dy)
            xs0, xs1 = max(0, dx), min(w, w + dx)
            yd0, yd1 = max(0, -dy), min(h, h - dy)
            xd0, xd1 = max(0, -dx), min(w, w - dx)
            if ys0 >= ys1 or xs0 >= xs1:
                continue
            out[ys0:ys1, xs0:xs1] |= mask[yd0:yd1, xd0:xd1]
    return out


def patch_mask_from_pixels(foreground: np.ndarray, patch_size: int = 8) -> np.ndarray:
    """[H,W] bool -> [Gy,Gx] bool (a patch is set if any pixel is set)."""
    h, w = foreground.shape
    gy, gx = patch_grid_shape(h, w, patch_size)
    return (
        foreground.reshape(gy, patch_size, gx, patch_size)
        .any(axis=(1, 3))
    )


def point_patch_mask(
    uv: np.ndarray,
    point_labels: np.ndarray | None,
    height: int,
    width: int,
    patch_size: int = 8,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """[Gy,Gx] bool: patches containing at least one labelled point."""
    gy, gx = patch_grid_shape(height, width, patch_size)
    mask = np.zeros((gy, gx), dtype=bool)
    if uv is None or len(uv) == 0:
        return mask
    uv = np.asarray(uv, dtype=np.float64)
    keep = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
    if valid is not None:
        keep &= np.asarray(valid, dtype=bool)
    if point_labels is not None:
        keep &= np.asarray(point_labels).reshape(-1) > 0
    if not keep.any():
        return mask
    gx_idx = np.floor(uv[keep, 0]).astype(np.int64) // patch_size
    gy_idx = np.floor(uv[keep, 1]).astype(np.int64) // patch_size
    inside = (
        (gx_idx >= 0) & (gx_idx < gx) & (gy_idx >= 0) & (gy_idx < gy)
    )
    mask[gy_idx[inside], gx_idx[inside]] = True
    return mask


def build_lookup(coords: np.ndarray, height: int, width: int,
                 patch_size: int = 8) -> np.ndarray:
    """Map global patch index -> local token index (-1 if absent)."""
    gy, gx = patch_grid_shape(height, width, patch_size)
    lookup = np.full(gy * gx, -1, dtype=np.int64)
    if len(coords):
        coords = np.asarray(coords, dtype=np.int64)
        lookup[coords[:, 0] * gx + coords[:, 1]] = np.arange(len(coords))
    return lookup


def points_to_tokens(
    uv: np.ndarray,
    point_labels: np.ndarray | None,
    coords: np.ndarray,
    height: int,
    width: int,
    patch_size: int = 8,
) -> np.ndarray:
    """Return the local token index of every point (-1 outside the RoI).

    ``point_labels`` is accepted for API symmetry but is deliberately *not*
    used: background points inside the RoI are still point features for the
    fusion block.  Only the segmentation loss uses ``label > 0``.
    """
    gy, gx = patch_grid_shape(height, width, patch_size)
    lookup = build_lookup(coords, height, width, patch_size)
    token = np.full(len(uv), -1, dtype=np.int64)
    if len(uv) == 0:
        return token
    uv = np.asarray(uv, dtype=np.float64)
    keep = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
    if not keep.any():
        return token
    gx_idx = np.floor(uv[keep, 0]).astype(np.int64) // patch_size
    gy_idx = np.floor(uv[keep, 1]).astype(np.int64) // patch_size
    inside = (
        (gx_idx >= 0) & (gx_idx < gx) & (gy_idx >= 0) & (gy_idx < gy)
    )
    sel = np.nonzero(keep)[0][inside]
    token[sel] = lookup[gy_idx[inside] * gx + gx_idx[inside]]
    return token


def build_roi(
    img_label: np.ndarray | None,
    uv: np.ndarray,
    point_labels: np.ndarray | None,
    height: int,
    width: int,
    patch_size: int = 8,
    dilate: float = 2.0,
) -> dict:
    """Build the union RoI and per-modality token masks.

    Returns
    -------
    dict with
        coords           [N_roi,2] int64 (gy,gx), row-major
        img_token_valid  [N_roi] bool
        pt_token_valid   [N_roi] bool
        point_token      [N_pts] int64 (-1 outside RoI)
        img_patch        [Gy,Gx] bool
        pt_patch         [Gy,Gx] bool
        roi_patch        [Gy,Gx] bool
    """
    gy, gx = patch_grid_shape(height, width, patch_size)
    rings, extra_px = split_dilate(dilate, patch_size)
    if img_label is not None:
        fore = np.asarray(img_label) > 0
        if extra_px > 0:
            fore = dilate_mask_pixels(fore, extra_px)
        img_patch = patch_mask_from_pixels(fore, patch_size)
    else:
        img_patch = np.zeros((gy, gx), dtype=bool)

    pt_patch = point_patch_mask(
        uv, point_labels, height, width, patch_size
    )
    union = img_patch | pt_patch
    roi = dilate_patch_mask(union, rings)
    coords = np.argwhere(roi).astype(np.int64)
    point_token = points_to_tokens(
        uv, point_labels, coords, height, width, patch_size
    )
    if len(coords):
        img_token_valid = img_patch[coords[:, 0], coords[:, 1]]
        pt_token_valid = pt_patch[coords[:, 0], coords[:, 1]]
    else:
        img_token_valid = np.zeros(0, dtype=bool)
        pt_token_valid = np.zeros(0, dtype=bool)
    return {
        "coords": coords,
        "img_token_valid": img_token_valid,
        "pt_token_valid": pt_token_valid,
        "point_token": point_token,
        "img_patch": img_patch,
        "pt_patch": pt_patch,
        "roi_patch": roi,
    }


def patch_offsets(radius: int) -> list[tuple[int, int]]:
    return [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dy or dx
    ]


_NEIGHBOURS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                (0, 1), (1, -1), (1, 0), (1, 1)]


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected components of a 2D bool mask.

    Returns ``(labels, count)`` with labels ``0..count-1`` and ``-1`` outside.
    Deterministic: components are numbered in row-major first-pixel order.
    """
    h, w = mask.shape
    labels = np.full((h, w), -1, dtype=np.int32)
    count = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or labels[y, x] >= 0:
                continue
            labels[y, x] = count
            q = deque([(y, x)])
            while q:
                cy, cx = q.popleft()
                for dy, dx in _NEIGHBOURS8:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        if mask[ny, nx] and labels[ny, nx] < 0:
                            labels[ny, nx] = count
                            q.append((ny, nx))
            count += 1
    return labels, count


def _neighbouring_roi(labels: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> int:
    """Most common non-negative ROI id in the 8-neighbourhood, or -1."""
    counts: dict[int, int] = {}
    h, w = labels.shape
    for y, x in zip(ys.tolist(), xs.tolist()):
        for dy, dx in _NEIGHBOURS8:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                rid = int(labels[ny, nx])
                if rid >= 0:
                    counts[rid] = counts.get(rid, 0) + 1
    if not counts:
        return -1
    return min(counts, key=lambda k: (-counts[k], k))


def build_instance_roi(
    img_label: np.ndarray | None,
    uv: np.ndarray,
    point_labels: np.ndarray | None,
    height: int,
    width: int,
    patch_size: int = 8,
    dilate: float = 2.0,
    primary_class: int = 1,
) -> dict:
    """Split the annotated region into per-bead ROI instances.

    * bead/primary-class patches define the instance seeds;
    * non-primary annotations (defects) touching a bead are merged into it;
    * a defect component that touches no bead becomes its own ROI;
    * context patches are assigned to the nearest ROI, so every token has
      exactly one ``roi_id`` (no duplicated dilated regions).

    ``dilate`` may be fractional: the whole-part becomes patch rings, the
    fractional part becomes a pixel-level expansion of the annotation mask.
    """
    gy, gx = patch_grid_shape(height, width, patch_size)
    rings, extra_px = split_dilate(dilate, patch_size)
    if img_label is not None:
        fore = np.asarray(img_label) > 0
        fore_primary = np.asarray(img_label) == int(primary_class)
        if extra_px > 0:
            fore = dilate_mask_pixels(fore, extra_px)
            fore_primary = dilate_mask_pixels(fore_primary, extra_px)
        img_patch = patch_mask_from_pixels(fore, patch_size)
    else:
        img_patch = np.zeros((gy, gx), dtype=bool)
    pt_patch = point_patch_mask(
        uv, point_labels, height, width, patch_size
    )
    if img_label is not None:
        img_primary = patch_mask_from_pixels(fore_primary, patch_size)
    else:
        img_primary = np.zeros((gy, gx), dtype=bool)
    pt_primary = point_patch_mask(
        uv,
        (np.asarray(point_labels) == int(primary_class))
        if point_labels is not None else None,
        height, width, patch_size,
    )
    core = img_primary | pt_primary
    if not core.any():
        # No primary class: keep each annotated component as its own ROI.
        core = img_patch | pt_patch
    if not core.any():
        empty = np.full((gy, gx), -1, dtype=np.int32)
        return {
            "roi_id_patch": empty,
            "roi_ids": np.zeros(0, dtype=np.int32),
            "coords": np.zeros((0, 2), dtype=np.int64),
            "token_roi": np.zeros(0, dtype=np.int32),
            "img_token_valid": np.zeros(0, dtype=bool),
            "pt_token_valid": np.zeros(0, dtype=bool),
            "point_token": np.zeros(len(uv), dtype=np.int64),
            "img_patch": img_patch,
            "pt_patch": pt_patch,
        }

    labels, n = connected_components(core)
    next_id = n
    annot = img_patch | pt_patch
    unassigned = annot & (labels < 0)
    if unassigned.any():
        comp, m = connected_components(unassigned)
        for cid in range(m):
            ys, xs = np.nonzero(comp == cid)
            rid = _neighbouring_roi(labels, ys, xs)
            if rid < 0:
                rid = next_id
                next_id += 1
            labels[ys, xs] = rid

    # Unique context assignment: multi-source BFS from every core patch.
    roi = labels.copy()
    q = deque()
    for y, x in np.argwhere(roi >= 0):
        q.append((int(y), int(x), int(roi[y, x])))
    for _ in range(rings):
        for _ in range(len(q)):
            y, x, rid = q.popleft()
            for dy, dx in _NEIGHBOURS8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < gy and 0 <= nx < gx and roi[ny, nx] < 0:
                    roi[ny, nx] = rid
                    q.append((ny, nx, rid))

    coords = np.argwhere(roi >= 0).astype(np.int64)
    token_roi = roi[coords[:, 0], coords[:, 1]].astype(np.int32)
    used = np.unique(token_roi).astype(np.int32)
    if len(used) and used.max() + 1 != len(used):
        # Compact ids after any gaps.
        remap = np.full(int(used.max()) + 1, -1, dtype=np.int32)
        remap[used] = np.arange(len(used), dtype=np.int32)
        token_roi = remap[token_roi]
        roi = np.where(roi >= 0, remap[np.clip(roi, 0, None)], -1)
        used = np.arange(len(used), dtype=np.int32)

    point_token = points_to_tokens(
        uv, point_labels, coords, height, width, patch_size
    )
    if len(coords):
        img_valid = img_patch[coords[:, 0], coords[:, 1]]
        pt_valid = pt_patch[coords[:, 0], coords[:, 1]]
    else:
        img_valid = np.zeros(0, dtype=bool)
        pt_valid = np.zeros(0, dtype=bool)
    return {
        "roi_id_patch": roi.astype(np.int32),
        "roi_ids": used,
        "coords": coords,
        "token_roi": token_roi,
        "img_token_valid": img_valid,
        "pt_token_valid": pt_valid,
        "point_token": point_token,
        "img_patch": img_patch,
        "pt_patch": pt_patch,
    }
