"""Paired RGB + organized point cloud dataset for OQ-PF segmentation.

Expected layout::

    <root>/<split>/<sample_id>/
        rgb.<png|jpg|jpeg>
        xyz.<npy|tiff|tif>     # [H, W, 3] organized point cloud
        label.<png|tif>        # [H, W] integer class ids (optional for test)

`xyz` may also be stored as `[3, H, W]`; both orders are accepted. The point
cloud is returned at its native resolution: `M3DMAdapter` resizes a copy for the
backbone and computes observation quality on the original points. Class ids must
be contiguous in ``[0, num_classes)``.

The dataset returns a single sample per item::

    {"rgb": [3,S,S] float, "organized_pc": [3,S,S] float,
     "label": [S,S] int64, "name": str}

`M3DMAdapter` is single-sample, so the training script uses
``batch_size=1`` and ``collate_single``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from dataset.mvtec3d_util import read_tiff_organized_pc

IMG_EXTS = (".png", ".jpg", ".jpeg")
PC_EXTS = (".npy", ".tiff", ".tif")
LABEL_EXTS = (".png", ".tif", ".tiff")


def _find(directory: Path, stem: str, exts) -> Path | None:
    for ext in exts:
        path = directory / f"{stem}{ext}"
        if path.exists():
            return path
    return None


class PairedSegDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        image_size: int = 224,
        require_label: bool = True,
        imagenet_norm: bool = True,
    ):
        self.root = Path(root)
        self.split_dir = self.root / split
        self.image_size = image_size
        self.require_label = require_label

        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"split directory not found: {self.split_dir}")
        self.samples = sorted(p for p in self.split_dir.iterdir() if p.is_dir())
        if not self.samples:
            raise FileNotFoundError(f"no sample directories under {self.split_dir}")

        from torchvision import transforms

        mean = [0.485, 0.456, 0.406] if imagenet_norm else [0.0, 0.0, 0.0]
        std = [0.229, 0.224, 0.225] if imagenet_norm else [1.0, 1.0, 1.0]
        self.rgb_transform = transforms.Compose(
            [
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _load_pc(self, directory: Path) -> torch.Tensor:
        path = _find(directory, "xyz", PC_EXTS)
        if path is None:
            raise FileNotFoundError(f"no xyz file in {directory}")

        if path.suffix == ".npy":
            pc = np.load(path)
            if pc.ndim != 3:
                raise ValueError(f"{path} must be [H,W,3] or [3,H,W], got {pc.shape}")
            if pc.shape[0] == 3 and pc.shape[-1] != 3:
                pc = np.transpose(pc, (1, 2, 0))
        else:
            pc = read_tiff_organized_pc(str(path))
            if pc.ndim != 3:
                raise ValueError(f"{path} must be [H,W,3], got {pc.shape}")

        # Keep the native resolution. `M3DMAdapter` resizes a copy for PFA and
        # computes observation quality on these original 3D points.
        return torch.tensor(pc).permute(2, 0, 1).float().contiguous()

    def _load_label_file(
        self, directory: Path, stem: str, fallback: torch.Tensor | None = None
    ) -> torch.Tensor:
        path = _find(directory, stem, LABEL_EXTS)
        if path is None:
            if fallback is not None:
                return fallback
            if self.require_label:
                raise FileNotFoundError(f"no {stem} file in {directory}")
            return torch.zeros(self.image_size, self.image_size, dtype=torch.long)

        # Do not use ToTensor here: it scales uint8 to [0,1] and would turn
        # every class id into 0 after the `.long()` cast.
        label = Image.open(path).convert("L")
        label = label.resize(
            (self.image_size, self.image_size), resample=Image.NEAREST
        )
        return torch.from_numpy(np.array(label)).long()

    def _load_label(self, directory: Path) -> torch.Tensor:
        return self._load_label_file(directory, "label")

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        directory = self.samples[idx]
        rgb_path = _find(directory, "rgb", IMG_EXTS)
        if rgb_path is None:
            raise FileNotFoundError(f"no rgb file in {directory}")

        rgb = self.rgb_transform(Image.open(rgb_path).convert("RGB"))
        label = self._load_label(directory)
        # Optional modality-specific annotations.  The image side may come from
        # manual polygon annotations (no background label) and the point side
        # from the CloudCompare classification; both fall back to `label`.
        img_label = self._load_label_file(directory, "img_label", fallback=label)
        pt_label = self._load_label_file(directory, "pt_label", fallback=label)
        return {
            "rgb": rgb,
            "organized_pc": self._load_pc(directory),
            "label": label,
            "img_label": img_label,
            "pt_label": pt_label,
            "name": directory.name,
        }


def collate_single(batch: list[dict]) -> dict:
    """M3DMAdapter is single-sample; enforce batch size 1."""
    if len(batch) != 1:
        raise ValueError(
            f"M3DMAdapter handles one sample per step, got batch of {len(batch)}"
        )
    return batch[0]


def build_dataset(
    root: str | Path, split: str, image_size: int = 224, require_label: bool = True
) -> PairedSegDataset:
    return PairedSegDataset(
        root=root, split=split, image_size=image_size, require_label=require_label
    )


# --------------------------------------------------------------------------- #
# Native-resolution 8x8 patch dataset
# --------------------------------------------------------------------------- #


class NativePatchDataset(Dataset):
    """Load native RGB + sparse points + RoI tokens (no resizing).

    Expected sample layout::

        rgb.png          native resolution
        img_label.png    native resolution (fallback: label.png)
        points.npz       xyz, uv, label, point_token
        roi.npz          coords, img_token_valid, pt_token_valid
        meta.json        width/height/patch_size/grid
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        patch_size: int = 8,
        roi_dilate: int = 2,
        max_tokens: int = 8192,
        max_points: int = 8192,
        normalize: bool = True,
        require_label: bool = True,
        seed: int = 0,
    ):
        self.root = Path(root)
        self.split_dir = self.root / split
        self.patch_size = int(patch_size)
        self.roi_dilate = int(roi_dilate)
        self.max_tokens = int(max_tokens)
        self.max_points = int(max_points)
        self.normalize = normalize
        self.require_label = require_label
        self.seed = int(seed)

        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"split directory not found: {self.split_dir}")
        self.samples = sorted(p for p in self.split_dir.iterdir() if p.is_dir())
        if not self.samples:
            raise FileNotFoundError(f"no sample directories under {self.split_dir}")

        self.mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def _read_meta(self, directory: Path) -> dict:
        path = directory / "meta.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        rgb = Image.open(_find(directory, "rgb", IMG_EXTS))
        return {"width": rgb.width, "height": rgb.height,
                "patch_size": self.patch_size}

    def _load_tokens(self, directory: Path, meta: dict, idx: int) -> dict:
        h, w = int(meta["height"]), int(meta["width"])
        p = int(meta.get("patch_size", self.patch_size))
        roi_path = directory / "roi.npz"
        points_path = directory / "points.npz"
        if not points_path.is_file():
            raise FileNotFoundError(f"no points.npz in {directory}")
        pts = np.load(points_path)
        xyz = np.asarray(pts["xyz"], dtype=np.float32).reshape(-1, 3)
        uv = np.asarray(pts["uv"], dtype=np.float64).reshape(-1, 2)
        labels = np.asarray(pts["label"], dtype=np.uint8).reshape(-1)

        img_label_path = _find(directory, "img_label", LABEL_EXTS)
        if img_label_path is None:
            img_label_path = _find(directory, "label", LABEL_EXTS)
        img_label = (
            np.asarray(Image.open(img_label_path).convert("L"))
            if img_label_path is not None else None
        )

        if roi_path.is_file():
            roi = np.load(roi_path)
            coords = np.asarray(roi["coords"], dtype=np.int64).reshape(-1, 2)
            img_valid = np.asarray(roi["img_token_valid"], dtype=bool).reshape(-1)
            pt_valid = np.asarray(roi["pt_token_valid"], dtype=bool).reshape(-1)
            point_token = np.asarray(
                pts["point_token"] if "point_token" in pts else np.full(len(uv), -1),
                dtype=np.int64,
            ).reshape(-1)
        else:
            from dataset.native_roi import build_roi

            built = build_roi(
                img_label, uv, labels, h, w, patch_size=p,
                dilate=self.roi_dilate,
            )
            coords = built["coords"]
            img_valid = built["img_token_valid"]
            pt_valid = built["pt_token_valid"]
            point_token = built["point_token"]

        if coords.size == 0:
            raise ValueError(f"empty RoI in {directory}")
        if len(coords) > self.max_tokens:
            coords, img_valid, pt_valid, point_token = self._cap_tokens(
                coords, img_valid, pt_valid, uv, labels, h, w, p, idx
            )

        keep_pts = point_token >= 0
        xyz = xyz[keep_pts]
        uv = uv[keep_pts]
        labels = labels[keep_pts]
        point_token = point_token[keep_pts]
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
        from dataset.native_roi import points_to_tokens

        rng = np.random.default_rng(self.seed + idx)
        fg = img_valid | pt_valid
        idx_fg = np.nonzero(fg)[0]
        idx_bg = np.nonzero(~fg)[0]
        if len(idx_fg) > self.max_tokens:
            idx_fg = rng.choice(
                idx_fg, size=self.max_tokens, replace=False
            )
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
        directory = self.samples[idx]
        meta = self._read_meta(directory)
        h, w = int(meta["height"]), int(meta["width"])
        p = int(meta.get("patch_size", self.patch_size))
        tokens = self._load_tokens(directory, meta, idx)
        coords = tokens["coords"]
        n = len(coords)

        rgb_path = _find(directory, "rgb", IMG_EXTS)
        if rgb_path is None:
            raise FileNotFoundError(f"no rgb file in {directory}")
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))

        img_label_path = _find(directory, "img_label", LABEL_EXTS)
        if img_label_path is None:
            img_label_path = _find(directory, "label", LABEL_EXTS)
        if img_label_path is None:
            if self.require_label:
                raise FileNotFoundError(f"no image label in {directory}")
            img_label = np.zeros((h, w), dtype=np.uint8)
        else:
            img_label = np.asarray(Image.open(img_label_path).convert("L"))

        ys = coords[:, 0] * p
        xs = coords[:, 1] * p
        yi = ys[:, None, None] + np.arange(p)[None, :, None]
        xi = xs[:, None, None] + np.arange(p)[None, None, :]
        patches = rgb[yi, xi]                         # [N,p,p,3] uint8
        patch_labels = img_label[yi, xi]              # [N,p,p] uint8

        x = patches.astype(np.float32) / 255.0
        if self.normalize:
            x = (x - self.mean) / self.std
        x = np.transpose(x, (0, 3, 1, 2)).copy()      # [N,3,p,p]

        point_valid = tokens["labels"] > 0
        # Density normaliser must use the *uncapped* projected cloud count,
        # otherwise max_points truncation inflates density by >100x.
        full_points = float(meta.get("points", len(tokens["xyz"])))
        points_per_pixel = full_points / float(max(h * w, 1))
        return {
            "points_per_pixel": torch.tensor(points_per_pixel, dtype=torch.float32),
            "rgb_patches": torch.from_numpy(x),
            "patch_coords": torch.from_numpy(coords.astype(np.int64)),
            "img_patch_labels": torch.from_numpy(
                patch_labels.astype(np.int64)
            ),
            "img_token_valid": torch.from_numpy(tokens["img_token_valid"]),
            "pt_token_valid": torch.from_numpy(tokens["pt_token_valid"]),
            "token_mask": torch.ones(n, dtype=torch.bool),
            "points": torch.from_numpy(tokens["xyz"]),
            "point_uv": torch.from_numpy(tokens["uv"].astype(np.float32)),
            "point_token": torch.from_numpy(tokens["point_token"]),
            "point_labels": torch.from_numpy(tokens["labels"].astype(np.int64)),
            "point_valid": torch.from_numpy(point_valid),
            "name": directory.name,
        }


def collate_native(batch: list[dict]) -> dict:
    """Pad variable-length RGB tokens; keep point sets as per-sample lists."""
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

    for i, item in enumerate(batch):
        n = item["rgb_patches"].shape[0]
        rgb_patches[i, :n] = item["rgb_patches"]
        coords[i, :n] = item["patch_coords"]
        labels[i, :n] = item["img_patch_labels"]
        token_mask[i, :n] = item["token_mask"]
        img_valid[i, :n] = item["img_token_valid"]
        pt_valid[i, :n] = item["pt_token_valid"]

    return {
        "points_per_pixel": torch.stack(
            [item["points_per_pixel"] for item in batch]
        ),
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
        "names": [item["name"] for item in batch],
    }


def build_native_dataset(
    root: str | Path,
    split: str,
    patch_size: int = 8,
    roi_dilate: int = 2,
    max_tokens: int = 8192,
    max_points: int = 8192,
    require_label: bool = True,
    seed: int = 0,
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
    )


# Per-instance implementation (one item per bead ROI).  Imported last so the
# names above are shadowed while the legacy classes remain available in
# ``dataset.native_dataset`` history.
from dataset.native_dataset import (  # noqa: E402,F401
    NativePatchDataset,
    build_native_dataset,
    collate_native,
)
