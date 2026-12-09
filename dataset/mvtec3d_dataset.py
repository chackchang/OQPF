"""Native MVTec 3D-AD dataset for masked cross-modal reconstruction.

Reads the raw ``rgb``/``xyz``/``gt`` files directly (no M3DM
``preprocessing.py`` and no 900x900 padding).  The dominant background plane is
removed in memory with a RANSAC fit; XYZ is converted from metres to millimetres
so it matches ``NativeAdapter(point_scale=[50, 50, 5])``.  For ``train`` the
same 16x16 pixel blocks are masked in both the RGB patches and the point cloud,
while the clean RGB/depth canvases and clean adapter tokens remain available as
reconstruction/distillation targets.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_fill_holes
from torch.utils.data import Dataset

from dataset.native_roi import fit_base_plane

RGB_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def _find(directory: Path, stem: str, exts=IMG_EXTS) -> Path | None:
    for ext in exts:
        p = directory / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


@lru_cache(maxsize=64)
def _load_raw(rgb_path: str, xyz_path: str, gt_path: str | None):
    import tifffile

    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    xyz = tifffile.imread(xyz_path).astype(np.float32)
    gt = (
        np.asarray(Image.open(gt_path).convert("L"))
        if gt_path else np.zeros(rgb.shape[:2], dtype=np.uint8)
    )
    return rgb, xyz, gt


def _remove_plane_memory(xyz: np.ndarray) -> np.ndarray:
    """Zero the dominant background plane, preserving the object cloud."""
    out = xyz.astype(np.float32).copy()
    valid = (out != 0).all(-1)
    if int(valid.sum()) < 3:
        return out
    edge = np.zeros_like(valid)
    edge[:10] = True
    edge[-10:] = True
    edge[:, :10] = True
    edge[:, -10:] = True
    pts = out[valid & edge]
    if pts.shape[0] < 3:
        pts = out[valid]
    plane = fit_base_plane(pts, iters=200, thresh=0.005, seed=0)
    if plane is not None:
        normal, d = plane
        dist = np.abs(out @ normal + d)
        keep = valid & (dist >= 0.005)
        out[~keep] = 0.0
    return out


class MVTec3DUnsupDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        class_name: str = "rope",
        split: str = "train",
        patch_size: int = 8,
        out_hw: tuple[int, int] | None = (400, 904),
        max_tokens: int = 8192,
        max_points: int = 32768,
        depth_scale: float = 10.0,
        block_size: int = 16,
        mask_ratio: float = 0.45,
        mask_mode: str = "asymmetric",
        train_mask: bool = True,
        seed: int = 0,
        limit_samples: int = 0,
        remove_plane: bool | None = None,
    ):
        self.root = Path(root)
        self.class_name = str(class_name)
        self.split = str(split)
        self.patch_size = int(patch_size)
        self.max_tokens = int(max_tokens)
        self.max_points = int(max_points)
        self.depth_scale = float(depth_scale)
        self.block_size = int(block_size)
        self.mask_ratio = float(mask_ratio)
        self.mask_mode = str(mask_mode)
        if self.mask_mode not in ("none", "symmetric", "asymmetric"):
            raise ValueError(f"unknown mask_mode: {mask_mode}")
        self.train_mask = bool(train_mask)
        self.seed = int(seed)

        class_dir = self.root / self.class_name
        stats_path = class_dir / "dataset_stats.json"
        stats = (
            json.loads(stats_path.read_text(encoding="utf-8"))
            if stats_path.is_file() else {}
        )
        if out_hw is None or tuple(int(x) for x in out_hw) == (0, 0):
            max_hw = stats.get("max_crop_hw")
            if max_hw:
                step = max(self.patch_size, self.block_size)
                out_hw = tuple(
                    int(np.ceil(int(x) / step)) * step for x in max_hw
                )
            else:
                out_hw = (400, 904)
        self.out_hw = (int(out_hw[0]), int(out_hw[1]))
        if remove_plane is None:
            remove_plane = not bool(stats.get("already_object_centered", False))
        self.remove_plane = bool(remove_plane)
        items = []
        if self.split == "train":
            base = class_dir / "train" / "good"
            for xyz in sorted((base / "xyz").glob("*.tiff")):
                rgb = _find(base / "rgb", xyz.stem)
                if rgb is not None:
                    items.append((rgb, xyz, None, 0, "good"))
        elif self.split == "val":
            base = class_dir / "validation" / "good"
            if not base.is_dir():
                base = class_dir / "test" / "good"
            for xyz in sorted((base / "xyz").glob("*.tiff")):
                rgb = _find(base / "rgb", xyz.stem)
                if rgb is not None:
                    items.append((rgb, xyz, None, 0, "good"))
        else:
            test_dir = class_dir / "test"
            for defect in sorted(p.name for p in test_dir.iterdir() if p.is_dir()):
                base = test_dir / defect
                for xyz in sorted((base / "xyz").glob("*.tiff")):
                    rgb = _find(base / "rgb", xyz.stem)
                    gt = _find(base / "gt", xyz.stem)
                    if rgb is not None:
                        label = 0 if defect == "good" else 1
                        items.append((rgb, xyz, gt, label, defect))
        if limit_samples > 0:
            items = items[: int(limit_samples)]
        if not items:
            hint = (
                " (dataset_stats.json reports normal_data_missing=true; "
                "add normal beads and rerun export_waam3d_benchmark.py)"
                if stats.get("normal_data_missing") else ""
            )
            raise FileNotFoundError(
                f"no samples under {class_dir} split={self.split}{hint}"
            )
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        rgb_path, xyz_path, gt_path, label, defect = self.items[idx]
        rgb_raw, xyz_raw, gt_raw = _load_raw(
            str(rgb_path), str(xyz_path),
            str(gt_path) if gt_path is not None else None,
        )
        xyz_clean_m = (
            _remove_plane_memory(xyz_raw)
            if self.remove_plane else xyz_raw.astype(np.float32)
        )
        valid = (xyz_clean_m != 0).all(-1)
        xyz_mm = xyz_clean_m * 1000.0

        H, W = self.out_hw
        rh, rw = rgb_raw.shape[:2]
        h, w = min(H, rh), min(W, rw)
        rgb_c = np.zeros((H, W, 3), dtype=np.uint8)
        xyz_c = np.zeros((H, W, 3), dtype=np.float32)
        gt_c = np.zeros((H, W), dtype=np.uint8)
        rgb_c[:h, :w] = rgb_raw[:h, :w]
        xyz_c[:h, :w] = xyz_mm[:h, :w]
        gt_c[:h, :w] = gt_raw[:h, :w]
        valid_c = (xyz_c != 0).all(-1)
        fg_c = binary_fill_holes(valid_c)

        rgb_norm = rgb_c.astype(np.float32) / 255.0
        rgb_norm = (rgb_norm - RGB_MEAN) / RGB_STD
        rgb_target = np.transpose(rgb_norm, (2, 0, 1)).astype(np.float32)

        z = xyz_c[..., 2]
        z_ref = float(np.median(z[valid_c])) if valid_c.any() else 0.0
        depth = np.zeros((H, W), dtype=np.float32)
        depth[valid_c] = (z[valid_c] - z_ref) / self.depth_scale
        depth_target = depth[None]

        p = self.patch_size
        gy, gx = H // p, W // p
        rgb_patches_clean = (
            rgb_target.reshape(3, gy, p, gx, p)
            .transpose(1, 3, 0, 2, 4)
            .reshape(gy * gx, 3, p, p)
            .copy()
        )
        coords = np.stack(
            np.meshgrid(np.arange(gy), np.arange(gx), indexing="ij"), -1
        ).reshape(-1, 2)

        ys, xs = np.nonzero(valid_c)
        pts = xyz_c[ys, xs]
        uv = np.stack([xs, ys], -1).astype(np.float32)
        tok = (ys // p) * gx + (xs // p)
        labels = np.ones(len(pts), dtype=np.int64)
        pvalid = np.ones(len(pts), dtype=bool)
        points_per_pixel = float(len(pts)) / float(H * W)

        img_valid = fg_c.reshape(gy, p, gx, p).any((1, 3)).reshape(-1)
        counts = np.bincount(tok, minlength=gy * gx) if len(tok) else np.zeros(gy * gx)
        pt_valid = counts > 0

        if len(pts) > self.max_points:
            rng = np.random.default_rng(self.seed + idx)
            keep = np.sort(rng.choice(len(pts), self.max_points, replace=False))
            pts, uv, tok, labels, pvalid = (
                pts[keep], uv[keep], tok[keep], labels[keep], pvalid[keep]
            )
            counts = np.bincount(tok, minlength=gy * gx)
            pt_valid = counts > 0

        rgb_patches = rgb_patches_clean.copy()
        block_mask = np.zeros((H, W), dtype=np.float32)
        block_token_mask = np.zeros(gy * gx, dtype=bool)
        mask_type = "none"
        if self.train_mask and self.split in ("train", "val") and \
                self.mask_mode != "none":
            rng = np.random.default_rng(self.seed + 100003 + idx)
            if self.mask_mode == "symmetric":
                choice = 0
            else:
                choice = int(rng.integers(0, 3))
            mask_type = ("symmetric", "point_missing", "rgb_missing")[choice]
            mask_rgb = mask_type in ("symmetric", "rgb_missing")
            mask_pts = mask_type in ("symmetric", "point_missing")

            bs = self.block_size
            by, bx = int(np.ceil(H / bs)), int(np.ceil(W / bs))
            fg_block = (
                fg_c.reshape(by, bs, bx, bs).any((1, 3))
                if H == by * bs and W == bx * bs else None
            )
            if fg_block is None:
                fg_block = np.zeros((by, bx), dtype=bool)
                for yy in range(by):
                    for xx in range(bx):
                        fg_block[yy, xx] = fg_c[
                            yy * bs:(yy + 1) * bs, xx * bs:(xx + 1) * bs
                        ].any()
            candidates = np.argwhere(fg_block)
            if len(candidates) == 0:
                candidates = np.argwhere(np.ones((by, bx), dtype=bool))
            n_pick = max(1, int(round(self.mask_ratio * len(candidates))))
            picked = candidates[rng.choice(len(candidates), n_pick, replace=False)]
            for yy, xx in picked:
                block_mask[
                    yy * bs:(yy + 1) * bs, xx * bs:(xx + 1) * bs
                ] = 1.0
            for k, (yy, xx) in enumerate(coords):
                if block_mask[yy * p:(yy + 1) * p, xx * p:(xx + 1) * p].any():
                    block_token_mask[k] = True

            if mask_rgb:
                rgb_patches[block_token_mask] = 0.0
            if mask_pts:
                keep_pts = ~block_token_mask[tok]
                pts, uv, tok, labels, pvalid = (
                    pts[keep_pts], uv[keep_pts], tok[keep_pts],
                    labels[keep_pts], pvalid[keep_pts],
                )
                counts = np.bincount(
                    tok, minlength=gy * gx
                ) if len(tok) else np.zeros(gy * gx)
                pt_valid = counts > 0

        clean_counts = np.bincount(
            (np.nonzero(valid_c)[0] // p) * gx
            + (np.nonzero(valid_c)[1] // p),
            minlength=gy * gx,
        ) if valid_c.any() else np.zeros(gy * gx)
        clean_pt_valid = clean_counts > 0

        cys, cxs = np.nonzero(valid_c)
        clean_pts = xyz_c[valid_c].astype(np.float32)
        clean_uv = np.stack([cxs, cys], -1).astype(np.float32)
        clean_tok = ((cys // p) * gx + (cxs // p)).astype(np.int64)
        if len(clean_pts) > self.max_points:
            rng = np.random.default_rng(self.seed + 200003 + idx)
            keep = np.sort(
                rng.choice(len(clean_pts), self.max_points, replace=False)
            )
            clean_pts, clean_uv, clean_tok = (
                clean_pts[keep], clean_uv[keep], clean_tok[keep]
            )

        return {
            "rgb_patches": torch.from_numpy(rgb_patches),
            "patch_coords": torch.from_numpy(coords.astype(np.int64)),
            "token_mask": torch.ones(gy * gx, dtype=torch.bool),
            "points": torch.from_numpy(pts.astype(np.float32)),
            "point_uv": torch.from_numpy(uv.astype(np.float32)),
            "point_token": torch.from_numpy(tok.astype(np.int64)),
            "point_labels": torch.from_numpy(labels.astype(np.int64)),
            "point_valid": torch.from_numpy(pvalid),
            "img_token_valid": torch.from_numpy(img_valid),
            "pt_token_valid": torch.from_numpy(pt_valid),
            "points_per_pixel": torch.tensor(points_per_pixel),
            "clean_rgb_patches": torch.from_numpy(rgb_patches_clean),
            "clean_points": torch.from_numpy(clean_pts),
            "clean_point_uv": torch.from_numpy(clean_uv),
            "clean_point_token": torch.from_numpy(clean_tok),
            "clean_point_labels": torch.ones(
                len(clean_pts), dtype=torch.int64
            ),
            "clean_point_valid": torch.ones(
                len(clean_pts), dtype=torch.bool
            ),
            "clean_img_token_valid": torch.from_numpy(img_valid),
            "clean_pt_token_valid": torch.from_numpy(clean_pt_valid),
            "rgb_target": torch.from_numpy(rgb_target),
            "depth_target": torch.from_numpy(depth_target),
            "depth_valid": torch.from_numpy(valid_c[None].astype(np.float32)),
            "fg_mask": torch.from_numpy(fg_c[None].astype(np.float32)),
            "block_mask": torch.from_numpy(block_mask[None]),
            "block_token_mask": torch.from_numpy(block_token_mask),
            "mask_type": mask_type,
            "gt_mask": torch.from_numpy((gt_c > 0)[None].astype(np.float32)),
            "label": int(label),
            "defect": defect,
            "sample_id": f"{defect}/{Path(xyz_path).stem}",
            "height": int(H), "width": int(W),
            "orig_height": int(rh), "orig_width": int(rw),
        }


def collate_mvtec3d_unsup(batch: list[dict]) -> dict:
    b = len(batch)
    n = max(item["rgb_patches"].shape[0] for item in batch)
    pch = batch[0]["rgb_patches"].shape[-1]

    def z(shape, dtype):
        return torch.zeros(shape, dtype=dtype)

    rgb = z((b, n, 3, pch, pch), batch[0]["rgb_patches"].dtype)
    clean_rgb = z((b, n, 3, pch, pch), batch[0]["rgb_patches"].dtype)
    coords = z((b, n, 2), torch.long)
    token_mask = z((b, n), torch.bool)
    img_valid = z((b, n), torch.bool)
    pt_valid = z((b, n), torch.bool)
    clean_img_valid = z((b, n), torch.bool)
    clean_pt_valid = z((b, n), torch.bool)
    block_tok = z((b, n), torch.bool)
    for i, item in enumerate(batch):
        k = item["rgb_patches"].shape[0]
        rgb[i, :k] = item["rgb_patches"]
        clean_rgb[i, :k] = item["clean_rgb_patches"]
        coords[i, :k] = item["patch_coords"]
        token_mask[i, :k] = item["token_mask"]
        img_valid[i, :k] = item["img_token_valid"]
        pt_valid[i, :k] = item["pt_token_valid"]
        clean_img_valid[i, :k] = item["clean_img_token_valid"]
        clean_pt_valid[i, :k] = item["clean_pt_token_valid"]
        block_tok[i, :k] = item["block_token_mask"]

    return {
        "rgb_patches": rgb,
        "clean_rgb_patches": clean_rgb,
        "patch_coords": coords,
        "token_mask": token_mask,
        "img_token_valid": img_valid,
        "pt_token_valid": pt_valid,
        "clean_img_token_valid": clean_img_valid,
        "clean_pt_token_valid": clean_pt_valid,
        "block_token_mask": block_tok,
        "points": [x["points"] for x in batch],
        "point_uv": [x["point_uv"] for x in batch],
        "point_token": [x["point_token"] for x in batch],
        "point_labels": [x["point_labels"] for x in batch],
        "point_valid": [x["point_valid"] for x in batch],
        "clean_points": [x["clean_points"] for x in batch],
        "clean_point_uv": [x["clean_point_uv"] for x in batch],
        "clean_point_token": [x["clean_point_token"] for x in batch],
        "clean_point_labels": [x["clean_point_labels"] for x in batch],
        "clean_point_valid": [x["clean_point_valid"] for x in batch],
        "points_per_pixel": torch.stack([x["points_per_pixel"] for x in batch]),
        "rgb_target": torch.stack([x["rgb_target"] for x in batch]),
        "depth_target": torch.stack([x["depth_target"] for x in batch]),
        "depth_valid": torch.stack([x["depth_valid"] for x in batch]),
        "fg_mask": torch.stack([x["fg_mask"] for x in batch]),
        "block_mask": torch.stack([x["block_mask"] for x in batch]),
        "gt_mask": torch.stack([x["gt_mask"] for x in batch]),
        "mask_type": [x["mask_type"] for x in batch],
        "label": torch.tensor([x["label"] for x in batch], dtype=torch.long),
        "defect": [x["defect"] for x in batch],
        "sample_id": [x["sample_id"] for x in batch],
        "height": [x["height"] for x in batch],
        "width": [x["width"] for x in batch],
        "orig_height": [x["orig_height"] for x in batch],
        "orig_width": [x["orig_width"] for x in batch],
    }