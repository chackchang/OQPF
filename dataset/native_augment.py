"""Synchronized 2D/3D augmentation for native 8x8 ROI tokens.

The native pipeline stores image patches, point projections and token
coordinates in the same pixel frame.  Geometric augmentation therefore has to
transform all three together; doing it only on the RGB tensor would silently
break the 2D-3D correspondence used by PFA and gPoE.
"""

from __future__ import annotations

import numpy as np


def choose_transform(
    rng: np.random.Generator,
    h: int,
    w: int,
    grid_h: int,
    grid_w: int,
    y0: int,
    x0: int,
) -> tuple[int, int]:
    """Pick a rotation/flip that keeps the rotated ROI inside the token grid.

    ``k`` is the number of counter-clockwise 90-degree rotations; ``flip`` is
    0 (none), 1 (horizontal) or 2 (vertical), applied after the rotation.
    """
    for k in rng.permutation(4).tolist():
        nh, nw = (h, w) if int(k) % 2 == 0 else (w, h)
        if y0 + nh > grid_h or x0 + nw > grid_w:
            continue
        return int(k), int(rng.integers(0, 3))
    return 0, int(rng.integers(0, 3))


def _rotate_uv(
    uv: np.ndarray, k: int, flip: int, width: int, height: int
) -> tuple[np.ndarray, int, int]:
    """Map continuous pixel coordinates through rotation then flip."""
    u = np.asarray(uv[:, 0], dtype=np.float64).copy()
    v = np.asarray(uv[:, 1], dtype=np.float64).copy()
    if k == 1:
        u, v = v, float(width) - u
    elif k == 2:
        u, v = float(width) - u, float(height) - v
    elif k == 3:
        u, v = float(height) - v, u

    new_w, new_h = (height, width) if k % 2 else (width, height)
    if flip == 1:
        u = float(new_w) - u
    elif flip == 2:
        v = float(new_h) - v
    return np.stack([u, v], axis=1), int(new_w), int(new_h)


def _rotate_xyz(
    xyz: np.ndarray, k: int, flip: int
) -> np.ndarray:
    """Rotate/flip point-cloud xy about the ROI point centroid; keep z."""
    if len(xyz) == 0:
        return xyz.copy()
    out = np.asarray(xyz, dtype=np.float32).copy()
    cx, cy = out[:, :2].mean(axis=0)
    x = out[:, 0] - cx
    y = out[:, 1] - cy
    if k == 1:
        x, y = y, -x
    elif k == 2:
        x, y = -x, -y
    elif k == 3:
        x, y = -y, x
    if flip == 1:
        x = -x
    elif flip == 2:
        y = -y
    out[:, 0] = x + cx
    out[:, 1] = y + cy
    return out


def apply_geometric(
    rgb_crop: np.ndarray,
    label_crop: np.ndarray,
    coords_rel: np.ndarray,
    uv_local: np.ndarray,
    xyz: np.ndarray,
    patch_size: int,
    k: int,
    flip: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply one synchronized transform to an ROI crop and its points."""
    rgb_t = np.rot90(rgb_crop, k)
    label_t = np.rot90(label_crop, k)
    if flip == 1:
        rgb_t = rgb_t[:, ::-1]
        label_t = label_t[:, ::-1]
    elif flip == 2:
        rgb_t = rgb_t[::-1, :]
        label_t = label_t[::-1, :]

    h, w = rgb_crop.shape[:2]
    p = int(patch_size)
    # coords are (gy, gx); _rotate_uv works in (u, v) = (x, y) order.
    centers = (np.asarray(coords_rel, dtype=np.float64)[:, ::-1] + 0.5) * p
    centers_t, new_w, new_h = _rotate_uv(centers, k, flip, w, h)
    coords_t = np.floor(centers_t / p).astype(np.int64)[:, ::-1]
    coords_t[:, 0] = np.clip(coords_t[:, 0], 0, new_h // p - 1)
    coords_t[:, 1] = np.clip(coords_t[:, 1], 0, new_w // p - 1)

    uv_t, _, _ = _rotate_uv(uv_local, k, flip, w, h)
    uv_t[:, 0] = np.clip(uv_t[:, 0], 0.0, max(new_w - 1.0, 0.0))
    uv_t[:, 1] = np.clip(uv_t[:, 1], 0.0, max(new_h - 1.0, 0.0))
    xyz_t = _rotate_xyz(xyz, k, flip)
    return rgb_t, label_t, coords_t, uv_t, xyz_t


def photometric_jitter(
    rgb: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Brightness/contrast/saturation + gamma + optional grayscale."""
    x = np.asarray(rgb, dtype=np.float32)
    if rng.random() < 0.25:
        gray = x @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
        x = np.repeat(gray[..., None], 3, axis=2)

    x *= rng.uniform(0.75, 1.25)
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * rng.uniform(0.75, 1.25) + mean
    gray = x @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    sat = rng.uniform(0.75, 1.25)
    x = gray[..., None] + (x - gray[..., None]) * sat
    x = 255.0 * np.power(
        np.clip(x / 255.0, 0.0, 1.0), rng.uniform(0.7, 1.4)
    )
    return np.clip(x, 0.0, 255.0).astype(np.uint8)