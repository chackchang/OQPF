"""Per-instance native dataset for the 8x8 token pipeline.

One training item is ``(frame, roi_id)``: a single bead instance plus its
unique dilated context.  A frame with K beads therefore yields K items without
duplicating the native RGB file.  RGB/labels/points/ROI arrays are cached in
memory (LRU) so shifting between ROIs of the same frame does not re-decode the
4096x3120 PNG.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from dataset.native_roi import (
    build_roi,
    patch_mask_from_pixels,
    points_to_tokens,
)

IMG_EXTS = (".png", ".jpg", ".jpeg")
LABEL_EXTS = (".png", ".tif", ".tiff")


def _find(directory: Path, stem: str, exts) -> Path | None:
    for ext in exts:
        path = directory / f"{stem}{ext}"
        if path.exists():
            return path
    return None


@lru_cache(maxsize=4)
def _cached_rgb_label(rgb_path: str, label_path: str):
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    label = (
        np.asarray(Image.open(label_path).convert("L"))
        if label_path else None
    )
    return rgb, label


@lru_cache(maxsize=4)
def _cached_points(path: str) -> dict:
    data = np.load(path)
    return {key: np.asarray(data[key]) for key in data.files}


@lru_cache(maxsize=4)
def _cached_rois(path: str) -> dict:
    data = np.load(path)
    return {key: np.asarray(data[key]) for key in data.files}


@lru_cache(maxsize=8)
def _cached_meta(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class NativePatchDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        patch_size: int = 8,
        roi_dilate: int = 2,
        max_tokens: int = 8192,
        max_points: int = 32768,
        normalize: bool = True,
        require_label: bool = True,
        seed: int = 0,
        roi_mode: str = "per_instance",
        roi_class: int = 1,
        point_include_background: bool = False,
        augment: bool = False,
        rare_oversample: dict[int, int] | None = None,
    ):
        self.root = Path(root)
        self.point_include_background = bool(point_include_background)
        self.split_dir = self.root / split
        self.patch_size = int(patch_size)
        self.roi_dilate = int(roi_dilate)
        self.max_tokens = int(max_tokens)
        self.max_points = int(max_points)
        self.normalize = normalize
        self.require_label = require_label
        self.seed = int(seed)
        self.roi_mode = str(roi_mode)
        self.roi_class = int(roi_class)
        self.augment = bool(augment)
        self._aug_rng = np.random.default_rng(self.seed + 20261203)

        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"split directory not found: {self.split_dir}")
        self.samples = sorted(p for p in self.split_dir.iterdir() if p.is_dir())
        if not self.samples:
            raise FileNotFoundError(f"no sample directories under {self.split_dir}")

        self.items: list[tuple[Path, int | None]] = []
        for sample in self.samples:
            rois_path = sample / "rois.npz"
            if self.roi_mode == "per_instance" and rois_path.is_file():
                roi = _cached_rois(str(rois_path))
                ids = np.unique(np.asarray(roi["token_roi"], dtype=np.int64))
                for rid in ids.tolist():
                    self.items.append((sample, int(rid)))
            else:
                self.items.append((sample, None))
        if not self.items:
            raise FileNotFoundError(f"no ROI items under {self.split_dir}")

        if rare_oversample:
            self._apply_rare_oversample(rare_oversample)

        self.mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.items)

    def _read_meta(self, directory: Path) -> dict:
        path = directory / "meta.json"
        if path.is_file():
            return _cached_meta(str(path))
        rgb = Image.open(_find(directory, "rgb", IMG_EXTS))
        return {"width": rgb.width, "height": rgb.height,
                "patch_size": self.patch_size}

    def _roi_classes(self, directory: Path, roi_id: int | None) -> set[int]:
        """Class ids present in the ground-truth crop of one training item."""
        meta = self._read_meta(directory)
        h, w = int(meta["height"]), int(meta["width"])
        p = int(meta.get("patch_size", self.patch_size))
        coords = None
        rois_path = directory / "rois.npz"
        roi_path = directory / "roi.npz"
        if rois_path.is_file():
            rois = _cached_rois(str(rois_path))
            coords = np.asarray(
                rois["coords"], dtype=np.int64
            ).reshape(-1, 2)
            if roi_id is not None:
                token_roi = np.asarray(
                    rois["token_roi"], dtype=np.int64
                ).reshape(-1)
                coords = coords[token_roi == int(roi_id)]
        elif roi_path.is_file():
            roi = _cached_rois(str(roi_path))
            coords = np.asarray(roi["coords"], dtype=np.int64).reshape(-1, 2)
        if coords is None or len(coords) == 0:
            y0, x0, y1, x1 = 0, 0, h // p, w // p
        else:
            y0, x0 = coords.min(0)
            y1, x1 = coords.max(0) + 1

        rgb_path = _find(directory, "rgb", IMG_EXTS)
        label_path = _find(directory, "label", LABEL_EXTS)
        if label_path is None:
            label_path = _find(directory, "img_label", LABEL_EXTS)
        if rgb_path is None or label_path is None:
            return set()
        _, unified = _cached_rgb_label(str(rgb_path), str(label_path))
        if unified is None:
            return set()
        crop = unified[int(y0) * p:int(y1) * p, int(x0) * p:int(x1) * p]
        return {int(v) for v in np.unique(crop)}

    def _apply_rare_oversample(self, mult_by_class: dict[int, int]) -> None:
        expanded: list[tuple[Path, int | None]] = []
        repeats: dict[int, int] = {}
        for sample, roi_id in self.items:
            classes = self._roi_classes(sample, roi_id)
            reps = 1
            for cls, mult in mult_by_class.items():
                if int(cls) in classes:
                    reps = max(reps, int(mult))
            expanded.extend([(sample, roi_id)] * reps)
            repeats[reps] = repeats.get(reps, 0) + 1
        self.items = expanded
        summary = ", ".join(f"x{k}:{v}" for k, v in sorted(repeats.items()))
        print(
            f"[data] rare oversample {mult_by_class}: "
            f"{len(expanded)} items ({summary})"
        )

    def _load_tokens(
        self, directory: Path, meta: dict, idx: int, roi_id: int | None
    ) -> dict:
        h, w = int(meta["height"]), int(meta["width"])
        p = int(meta.get("patch_size", self.patch_size))
        pts = _cached_points(str(directory / "points.npz"))
        xyz = np.asarray(pts["xyz"], dtype=np.float32).reshape(-1, 3)
        uv = np.asarray(pts["uv"], dtype=np.float64).reshape(-1, 2)

        # Unified GT: every pixel/point uses label.png, not img_label/pt_label.
        rgb_path = _find(directory, "rgb", IMG_EXTS)
        label_path = _find(directory, "label", LABEL_EXTS)
        if label_path is None:
            label_path = _find(directory, "img_label", LABEL_EXTS)
        unified = None
        if rgb_path is not None:
            _, unified = _cached_rgb_label(
                str(rgb_path), str(label_path) if label_path else ""
            )
        if unified is not None:
            u = np.floor(uv[:, 0]).astype(np.int64)
            v = np.floor(uv[:, 1]).astype(np.int64)
            inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            labels = np.zeros(uv.shape[0], dtype=np.uint8)
            labels[inside] = unified[v[inside], u[inside]]
        else:
            labels = np.asarray(pts["label"], dtype=np.uint8).reshape(-1)

        rois_path = directory / "rois.npz"
        roi_path = directory / "roi.npz"
        if rois_path.is_file():
            rois = _cached_rois(str(rois_path))
            coords_all = np.asarray(rois["coords"], dtype=np.int64).reshape(-1, 2)
            token_roi = np.asarray(rois["token_roi"], dtype=np.int64).reshape(-1)
            img_all = np.asarray(rois["img_token_valid"], dtype=bool).reshape(-1)
            pt_all = np.asarray(rois["pt_token_valid"], dtype=bool).reshape(-1)
            if roi_id is None:
                keep_idx = np.arange(len(coords_all), dtype=np.int64)
            else:
                keep_idx = np.nonzero(token_roi == int(roi_id))[0]
            coords = coords_all[keep_idx]
            img_valid = img_all[keep_idx]
            pt_valid = pt_all[keep_idx]
            if "point_token" in pts:
                old = np.asarray(pts["point_token"], dtype=np.int64).reshape(-1)
                remap = np.full(len(coords_all), -1, dtype=np.int64)
                remap[keep_idx] = np.arange(len(keep_idx), dtype=np.int64)
                point_token = np.full_like(old, -1)
                has = old >= 0
                point_token[has] = remap[old[has]]
            else:
                point_token = points_to_tokens(
                    uv, labels, coords, h, w, p
                )
        else:
            # Fallback: union ROI or recompute from annotations.
            if roi_path.is_file():
                roi = _cached_rois(str(roi_path))
                coords = np.asarray(roi["coords"], dtype=np.int64).reshape(-1, 2)
                img_valid = np.asarray(
                    roi["img_token_valid"], dtype=bool
                ).reshape(-1)
                pt_valid = np.asarray(
                    roi["pt_token_valid"], dtype=bool
                ).reshape(-1)
                key = (
                    "point_token_union"
                    if "point_token_union" in pts else "point_token"
                )
                if key in pts:
                    point_token = np.asarray(pts[key], dtype=np.int64).reshape(-1)
                else:
                    point_token = points_to_tokens(
                        uv, labels, coords, h, w, p
                    )
            else:
                img_label = unified
                built = build_roi(
                    img_label, uv, labels, h, w, patch_size=p,
                    dilate=self.roi_dilate,
                )
                coords = built["coords"]
                img_valid = built["img_token_valid"]
                pt_valid = built["pt_token_valid"]
                point_token = built["point_token"]

        if unified is not None:
            label_patch = patch_mask_from_pixels(unified > 0, p)
            img_valid = label_patch[coords[:, 0], coords[:, 1]]
            pt_valid = img_valid.copy()

        if coords.size == 0:
            raise ValueError(f"empty ROI in {directory} (roi_id={roi_id})")
        if len(coords) > self.max_tokens:
            coords, img_valid, pt_valid, point_token = self._cap_tokens(
                coords, img_valid, pt_valid, uv, labels, h, w, p, idx
            )

        keep_pts = point_token >= 0
        xyz = xyz[keep_pts]
        uv = uv[keep_pts]
        labels = labels[keep_pts]
        point_token = point_token[keep_pts]
        if point_token.size and int(point_token.max()) >= len(coords):
            raise AssertionError(
                f"point_token max {int(point_token.max())} >= N_tokens "
                f"{len(coords)} in {directory} roi_id={roi_id}"
            )
        if len(xyz) > self.max_points:
            keep = self._cap_points(labels, idx)
            xyz = xyz[keep]
            uv = uv[keep]
            labels = labels[keep]
            point_token = point_token[keep]

        return {
            "coords": coords,
            "img_token_valid": img_valid,
            "pt_token_valid": pt_valid,
            "xyz": xyz,
            "uv": uv,
            "labels": labels,
            "point_token": point_token,
        }

    def _cap_tokens(
        self, coords, img_valid, pt_valid, uv, labels, h, w, p, idx
    ):
        rng = np.random.default_rng(self.seed + idx)
        fg = img_valid | pt_valid
        idx_fg = np.nonzero(fg)[0]
        idx_bg = np.nonzero(~fg)[0]
        if len(idx_fg) > self.max_tokens:
            idx_fg = rng.choice(idx_fg, size=self.max_tokens, replace=False)
            keep = np.sort(idx_fg)
        else:
            room = self.max_tokens - len(idx_fg)
            fill = (
                idx_bg if len(idx_bg) <= room
                else rng.choice(idx_bg, size=room, replace=False)
            )
            keep = np.sort(np.concatenate([idx_fg, fill]))
        coords = coords[keep]
        img_valid = img_valid[keep]
        pt_valid = pt_valid[keep]
        point_token = points_to_tokens(
            uv, labels, coords, h, w, patch_size=p
        )
        return coords, img_valid, pt_valid, point_token

    def _cap_points(self, labels: np.ndarray, idx: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 100003 + idx)
        fg = np.nonzero(labels > 0)[0]
        bg = np.nonzero(labels == 0)[0]
        if len(fg) > self.max_points:
            return np.sort(rng.choice(fg, size=self.max_points, replace=False))
        room = self.max_points - len(fg)
        fill = (
            bg if len(bg) <= room
            else rng.choice(bg, size=room, replace=False)
        )
        return np.sort(np.concatenate([fg, fill]))

    def __getitem__(self, idx: int) -> dict:
        directory, roi_id = self.items[idx]
        meta = self._read_meta(directory)
        h, w = int(meta["height"]), int(meta["width"])
        p = int(meta.get("patch_size", self.patch_size))
        tokens = self._load_tokens(directory, meta, idx, roi_id)
        coords = tokens["coords"]
        n = len(coords)

        rgb_path = _find(directory, "rgb", IMG_EXTS)
        if rgb_path is None:
            raise FileNotFoundError(f"no rgb file in {directory}")
        # Use the merged label.png for both heads' GT.
        img_label_path = _find(directory, "label", LABEL_EXTS)
        if img_label_path is None:
            img_label_path = _find(directory, "img_label", LABEL_EXTS)
        if img_label_path is None and self.require_label:
            raise FileNotFoundError(f"no image label in {directory}")
        rgb, img_label = _cached_rgb_label(
            str(rgb_path), str(img_label_path) if img_label_path else ""
        )
        if img_label is None:
            img_label = np.zeros((h, w), dtype=np.uint8)

        # Dense ROI target aligned with the new 2D convolutional image head.
        y0 = int(coords[:, 0].min())
        y1 = int(coords[:, 0].max()) + 1
        x0 = int(coords[:, 1].min())
        x1 = int(coords[:, 1].max()) + 1
        gy, gx = h // p, w // p

        full_points = float(meta.get("points", len(tokens["xyz"])))
        points_per_pixel = full_points / float(max(h * w, 1))

        if self.augment:
            from dataset.native_augment import (
                apply_geometric,
                choose_transform,
                photometric_jitter,
            )

            k, flip = choose_transform(
                self._aug_rng, y1 - y0, x1 - x0, gy, gx, y0, x0
            )
            rel = coords - np.asarray([y0, x0], dtype=np.int64)
            rgb_crop = rgb[y0 * p:y1 * p, x0 * p:x1 * p].copy()
            label_crop = img_label[y0 * p:y1 * p, x0 * p:x1 * p].copy()

            sel = tokens["point_token"] >= 0
            uv_local = tokens["uv"][sel] - np.asarray(
                [x0 * p, y0 * p], dtype=np.float64
            )
            rgb_crop, label_crop, rel, uv_local, xyz = apply_geometric(
                rgb_crop, label_crop, rel, uv_local, tokens["xyz"][sel],
                p, k, flip,
            )
            rgb_crop = photometric_jitter(rgb_crop, self._aug_rng)

            coords = rel + np.asarray([y0, x0], dtype=np.int64)
            uv = uv_local + np.asarray([x0 * p, y0 * p], dtype=np.float64)
            labels = tokens["labels"][sel]
            point_token = points_to_tokens(uv, labels, coords, h, w, p)
            keep = point_token >= 0
            xyz = xyz[keep]
            uv = uv[keep]
            labels = labels[keep]
            point_token = point_token[keep]

            ys = rel[:, 0] * p
            xs = rel[:, 1] * p
            yi = ys[:, None, None] + np.arange(p)[None, :, None]
            xi = xs[:, None, None] + np.arange(p)[None, None, :]
            patches = rgb_crop[yi, xi]                 # [N,p,p,3]
            patch_labels = label_crop[yi, xi]          # [N,p,p]
            img_valid = (patch_labels > 0).any(axis=(1, 2))
            pt_valid = img_valid.copy()
            roi_box = np.asarray(
                [y0, x0, rel[:, 0].max() + 1, rel[:, 1].max() + 1],
                dtype=np.int64,
            )
            roi_label = label_crop
        else:
            ys = coords[:, 0] * p
            xs = coords[:, 1] * p
            yi = ys[:, None, None] + np.arange(p)[None, :, None]
            xi = xs[:, None, None] + np.arange(p)[None, None, :]
            patches = rgb[yi, xi]                     # [N,p,p,3]
            patch_labels = img_label[yi, xi]          # [N,p,p]
            xyz = tokens["xyz"]
            uv = tokens["uv"]
            labels = tokens["labels"]
            point_token = tokens["point_token"]
            img_valid = tokens["img_token_valid"]
            pt_valid = tokens["pt_token_valid"]
            roi_box = np.asarray(
                [y0, x0, y1 - y0, x1 - x0], dtype=np.int64
            )
            roi_label = img_label[
                y0 * p:y1 * p, x0 * p:x1 * p
            ].copy()

        x = patches.astype(np.float32) / 255.0
        if self.normalize:
            x = (x - self.mean) / self.std
        x = np.transpose(x, (0, 3, 1, 2)).copy()

        point_valid = (
            np.ones(len(labels), dtype=bool)
            if self.point_include_background
            else labels > 0
        )
        n = len(coords)

        return {
            "roi_box": torch.from_numpy(roi_box),
            "roi_label": torch.from_numpy(roi_label.astype(np.int64)),
            "points_per_pixel": torch.tensor(points_per_pixel, dtype=torch.float32),
            "rgb_patches": torch.from_numpy(x),
            "patch_coords": torch.from_numpy(coords.astype(np.int64)),
            "img_patch_labels": torch.from_numpy(
                patch_labels.astype(np.int64)
            ),
            "img_token_valid": torch.from_numpy(img_valid),
            "pt_token_valid": torch.from_numpy(pt_valid),
            "token_mask": torch.ones(n, dtype=torch.bool),
            "points": torch.from_numpy(xyz.astype(np.float32)),
            "point_uv": torch.from_numpy(uv.astype(np.float32)),
            "point_token": torch.from_numpy(point_token),
            "point_labels": torch.from_numpy(labels.astype(np.int64)),
            "point_valid": torch.from_numpy(point_valid),
            "frame": directory.name,
            "roi_id": -1 if roi_id is None else int(roi_id),
            "height": h,
            "width": w,
            "name": f"{directory.name}:roi{roi_id}",
        }


def collate_native(batch: list[dict]) -> dict:
    b = len(batch)
    nmax = max(item["rgb_patches"].shape[0] for item in batch)
    p = batch[0]["rgb_patches"].shape[-1]
    c = batch[0]["rgb_patches"].shape[1]

    def zeros(shape, dtype):
        return torch.zeros(shape, dtype=dtype)

    rgb_patches = zeros((b, nmax, c, p, p), batch[0]["rgb_patches"].dtype)
    coords = zeros((b, nmax, 2), torch.long)
    labels = zeros((b, nmax, p, p), torch.long)
    token_mask = zeros((b, nmax), torch.bool)
    img_valid = zeros((b, nmax), torch.bool)
    pt_valid = zeros((b, nmax), torch.bool)
    hmax = max(item["roi_label"].shape[0] for item in batch)
    wmax = max(item["roi_label"].shape[1] for item in batch)
    roi_labels = torch.full((b, hmax, wmax), 255, dtype=torch.long)
    roi_boxes = zeros((b, 4), torch.long)

    for i, item in enumerate(batch):
        n = item["rgb_patches"].shape[0]
        rgb_patches[i, :n] = item["rgb_patches"]
        coords[i, :n] = item["patch_coords"]
        labels[i, :n] = item["img_patch_labels"]
        token_mask[i, :n] = item["token_mask"]
        img_valid[i, :n] = item["img_token_valid"]
        pt_valid[i, :n] = item["pt_token_valid"]
        rh, rw = item["roi_label"].shape
        roi_labels[i, :rh, :rw] = item["roi_label"]
        roi_boxes[i] = item["roi_box"]

    return {
        "points_per_pixel": torch.stack(
            [item["points_per_pixel"] for item in batch]
        ),
        "roi_box": roi_boxes,
        "roi_label": roi_labels,
        "rgb_patches": rgb_patches,
        "patch_coords": coords,
        "img_patch_labels": labels,
        "token_mask": token_mask,
        "img_token_valid": img_valid,
        "pt_token_valid": pt_valid,
        "points": [item["points"] for item in batch],
        "point_uv": [item["point_uv"] for item in batch],
        "point_token": [item["point_token"] for item in batch],
        "point_labels": [item["point_labels"] for item in batch],
        "point_valid": [item["point_valid"] for item in batch],
        "frames": [item["frame"] for item in batch],
        "roi_ids": [item["roi_id"] for item in batch],
        "heights": [item["height"] for item in batch],
        "widths": [item["width"] for item in batch],
        "names": [item["name"] for item in batch],
    }


def build_native_dataset(
    root: str | Path,
    split: str,
    patch_size: int = 8,
    roi_dilate: int = 2,
    max_tokens: int = 8192,
    max_points: int = 32768,
    require_label: bool = True,
    seed: int = 0,
    roi_mode: str = "per_instance",
    roi_class: int = 1,
    point_include_background: bool = False,
    augment: bool = False,
    rare_oversample: dict[int, int] | None = None,
) -> NativePatchDataset:
    return NativePatchDataset(
        root=root,
        split=split,
        patch_size=patch_size,
        roi_dilate=roi_dilate,
        max_tokens=max_tokens,
        max_points=max_points,
        require_label=require_label,
        seed=seed,
        roi_mode=roi_mode,
        roi_class=roi_class,
        point_include_background=point_include_background,
        augment=augment,
        rare_oversample=rare_oversample,
    )
