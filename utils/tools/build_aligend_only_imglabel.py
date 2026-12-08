"""Build one native-resolution sample from RGB + point cloud + LabelMe only.

The 2D LabelMe JSON is the single annotation source:

* ``label.png`` is rendered directly from LabelMe at native resolution;
* every projected 3D point gets its class by sampling ``label.png`` at its
  pixel coordinate (points outside polygons become background 0);
* RoI tokens are driven entirely by ``label.png`` (no per-point label input,
  no ``img_label.png`` / ``pt_label.png`` side files).

Example::

    python utils/tools/build_aligend_only_imglabel.py \
        --points data/frame/points.pcd \
        --rgb data/frame/rgb.png \
        --labelme data/frame/labelme.json \
        --calib alignment_test/calib.npz \
        --calib-map alignment_test/calib_map.npy \
        --out-dir datasets/waam_official/train/frame_0022
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))

import numpy as np
from PIL import Image

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes
from dataset.labelme import render_labelme
from dataset.native_roi import build_instance_roi, build_roi, patch_grid_shape


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build one LabelMe-only native-resolution sample"
    )
    p.add_argument("--points", required=True,
                   help="raw point cloud: .pcd / .ply / .txt / .npy (XYZ only)")
    p.add_argument("--rgb", required=True, help="RGB image of the same frame")
    p.add_argument("--labelme", required=True,
                   help="LabelMe JSON with class polygons/circles")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--patch-size", default=8, type=int,
                   help="native patch size; must be 8 for DINO ViT-B/8")
    p.add_argument("--roi-dilate", default=2.0, type=float,
                   help="expand the annotation RoI by N patches; the "
                        "fractional part (e.g. 0.5 = 4 px) is applied at "
                        "pixel resolution.  Default 2.0 matches the "
                        "context used when the best.pt checkpoints were "
                        "trained")
    p.add_argument("--roi-class", default=1, type=int,
                   help="primary class id (bead) used to seed per-instance ROIs")
    p.add_argument("--classes", default=str(CLASSES_PATH),
                   help="class definition YAML")
    p.add_argument("--sdk-lib", default="", help="VzNL SDK shared library")
    p.add_argument("--sdk-handle", default=0, type=int,
                   help="VZNLRGBCLOUDPOINTTOOL handle")
    p.add_argument("--calib", default="",
                   help="cached calibration .npz; enables the offline path")
    p.add_argument("--calib-map", default="",
                   help="cached ppMapData .npy; required with --calib")
    return p


def load_points(path: Path) -> np.ndarray:
    """Load XYZ points only; any classification column is ignored."""
    suffix = path.suffix.lower()
    if suffix in {".pcd", ".ply"}:
        from point_rgb_transpose import read_pointcloud

        points, _, _ = read_pointcloud(path)
        return np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if suffix in {".txt", ".xyz"}:
        first = path.open("r", encoding="utf-8", errors="ignore").readline()
        skip = 1 if first.lstrip().startswith("//") else 0
        raw = np.loadtxt(str(path), skiprows=skip)
        raw = raw[None, :] if raw.ndim == 1 else raw
        return np.asarray(raw[:, :3], dtype=np.float64)
    if suffix == ".npy":
        arr = np.load(path)
        arr = arr[None, :] if arr.ndim == 1 else arr
        return np.asarray(arr[:, :3], dtype=np.float64)
    raise ValueError(f"unsupported point cloud format: {path.suffix}")


def project_points(args, points: np.ndarray, width: int, height: int):
    """Project 3D scan-head points into native raw RGB pixels."""
    if args.calib:
        if not args.calib_map:
            raise ValueError("--calib-map is required together with --calib")
        from point_rgb_transpose import (
            load_calib,
            project_3d_to_rgb_with_map,
        )

        intrinsic, calib = load_calib(args.calib)
        map_data = np.load(args.calib_map)
        uv, in_image = project_3d_to_rgb_with_map(
            points, intrinsic, calib, map_data, width, height
        )
        return uv, in_image, "offline calib + map"

    # Imported lazily so the offline path does not drag in torch/SDK.
    from oqpf.sdk_bridge import RGBCloudPointSDK

    sdk = RGBCloudPointSDK(args.sdk_lib or None, handle=args.sdk_handle or None)
    if not sdk.available:
        raise RuntimeError(
            "The VzNL RGB point-cloud SDK is required when --calib is not "
            "given. Pass --calib/--calib-map or --sdk-lib/--sdk-handle."
        )
    uv = np.asarray(sdk.project_numpy(points), dtype=np.float64)
    in_image = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
    return uv, in_image, "SDK 3D->2D"


def sample_labels_from_image(
    label: np.ndarray, uv: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Assign each projected point the class at its floor(uv) pixel."""
    labels = np.zeros(len(uv), dtype=np.uint8)
    if len(uv) == 0:
        return labels
    u = np.floor(uv[:, 0]).astype(np.int64)
    v = np.floor(uv[:, 1]).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    labels[inside] = label[v[inside], u[inside]].astype(np.uint8)
    return labels


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_classes(args.classes)

    rgb_path = Path(args.rgb)
    rgb = Image.open(rgb_path).convert("RGB")
    width, height = rgb.size
    gy, gx = patch_grid_shape(height, width, args.patch_size)
    if args.patch_size != 8:
        warnings.warn(
            f"patch_size={args.patch_size}; the DINO ViT-B/8 backbone expects 8",
            RuntimeWarning,
        )

    points = load_points(Path(args.points))

    # LabelMe is the only annotation source: render the dense label image.
    label = render_labelme(
        args.labelme, width, height, (width, height), cfg
    ).astype(np.uint8)
    Image.fromarray(label, mode="L").save(out_dir / "label.png")
    rgb.save(out_dir / "rgb.png")

    uv, in_image, mode = project_points(args, points, width, height)
    keep = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1]) & in_image
    points_v = points[keep]
    uv_v = uv[keep]
    labels_v = sample_labels_from_image(label, uv_v, width, height)

    # RoI geometry is determined by label.png only; point labels are used for
    # the point-wise loss but do not expand the token grid.  Pass an all-zero
    # point-label array (not None: point_patch_mask treats None as "all points
    # are valid", which would make the ROI cover the whole cloud).
    empty_point_labels = np.zeros(len(uv_v), dtype=np.uint8)
    roi = build_roi(
        label,
        uv_v,
        empty_point_labels,
        height,
        width,
        patch_size=args.patch_size,
        dilate=args.roi_dilate,
    )
    rois = build_instance_roi(
        label,
        uv_v,
        empty_point_labels,
        height,
        width,
        patch_size=args.patch_size,
        dilate=args.roi_dilate,
        primary_class=args.roi_class,
    )
    coords = roi["coords"]

    np.savez_compressed(
        out_dir / "points.npz",
        xyz=points_v.astype(np.float32),
        uv=uv_v.astype(np.float32),
        label=labels_v.astype(np.uint8),
        # per-instance token order (matches rois.npz coords)
        point_token=rois["point_token"].astype(np.int64),
        # legacy union order (matches roi.npz coords)
        point_token_union=roi["point_token"].astype(np.int64),
    )
    np.savez_compressed(
        out_dir / "roi.npz",
        coords=coords.astype(np.int32),
        img_token_valid=roi["img_token_valid"],
        pt_token_valid=roi["pt_token_valid"],
        patch_size=np.int32(args.patch_size),
        grid=np.asarray([gy, gx], dtype=np.int32),
        roi_dilate=np.float32(args.roi_dilate),
    )
    np.savez_compressed(
        out_dir / "rois.npz",
        roi_id_patch=rois["roi_id_patch"].astype(np.int16),
        roi_ids=rois["roi_ids"].astype(np.int32),
        coords=rois["coords"].astype(np.int32),
        token_roi=rois["token_roi"].astype(np.int16),
        img_token_valid=rois["img_token_valid"],
        pt_token_valid=rois["pt_token_valid"],
        patch_size=np.int32(args.patch_size),
        grid=np.asarray([gy, gx], dtype=np.int32),
        roi_dilate=np.float32(args.roi_dilate),
        roi_class=np.int32(args.roi_class),
    )

    counts = {
        cdef.name: int((label == cdef.id).sum())
        for cdef in cfg.sorted_by_priority()
        if cdef.id != 0
    }
    meta = {
        "width": width,
        "height": height,
        "patch_size": args.patch_size,
        "grid": [gy, gx],
        "roi_dilate": args.roi_dilate,
        "roi_class": args.roi_class,
        "roi_tokens": int(len(coords)),
        "roi_instances": int(len(rois["roi_ids"])),
        "roi_token_counts": {
            int(k): int((rois["token_roi"] == k).sum())
            for k in rois["roi_ids"]
        },
        "points": int(points_v.shape[0]),
        "classes": [c.name for c in cfg.sorted_by_priority()],
        "class_pixels": counts,
        "mode": mode,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    count_str = ", ".join(f"{k}_px={v}" for k, v in counts.items())
    print(
        f"[build] {out_dir}: mode={mode} image={width}x{height} "
        f"grid={gx}x{gy} points={points.shape[0]} projected={points_v.shape[0]} "
        f"roi_tokens={len(coords)} roi_instances={len(rois['roi_ids'])} "
        f"roi_token_counts={meta['roi_token_counts']} {count_str}"
    )


if __name__ == "__main__":
    main()
