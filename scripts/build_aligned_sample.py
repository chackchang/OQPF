"""Build a native-resolution aligned sample from a raw RGB frame + point cloud.

No image resizing is performed.  The RGB frame keeps its original
``(H, W)`` resolution and the point cloud is projected into the same native
pixel coordinates through the cached official calibration
(``VzNL_GetRGBCalibParamDirect`` K/M + ``ppMapData``).

Outputs::

    <out-dir>/
        rgb.png          original resolution RGB
        img_label.png    labelme polygons at original resolution
        pt_label.png     point-cloud labels splatted at original resolution
        label.png        merged (point labels win; image-only classes copied)
        points.npz       sparse xyz / uv / label / point_token
        roi.npz          8x8 patch RoI coordinates and per-modality masks
        meta.json        resolution, patch size, dilation, counts

Class ids and source mappings come from ``configs/classes.yaml``.

Offline example::

    python scripts/build_aligned_sample.py \
        --points "data/第二块板，1/2026-11-12-15-46-33_RTPointCloud.remaining.txt" \
        --labels "data/第二块板，1/2026-11-12-15-46-33_RTPointCloud.remaining.txt" \
        --label-column 6 \
        --rgb "data/第二块板，1/2026-11-12-15-46-46_SaveImage.png" \
        --labelme "data/第二块板，1/2026-11-12-15-46-46_SaveImage.json" \
        --calib alignment_test/calib.npz \
        --calib-map alignment_test/calib_map.npy \
        --out-dir datasets/waam_official/train/frame_0001
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

import numpy as np
from PIL import Image

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes
from dataset.labelme import render_labelme
from dataset.native_roi import build_instance_roi, build_roi, patch_grid_shape


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build one native-resolution WAAM sample")
    p.add_argument("--points", required=True,
                   help="point cloud: .pcd, .ply, or .txt (X Y Z R G B Class)")
    p.add_argument("--labels", default="",
                   help="per-point labels (.npy or .txt). Defaults to --points "
                        "when it already contains a classification column")
    p.add_argument("--label-column", default=6, type=int,
                   help="0-based column of the classification field in a .txt")
    p.add_argument("--rgb", required=True, help="RGB image of the same frame")
    p.add_argument("--labelme", default="",
                   help="optional labelme JSON with class polygons/circles")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--patch-size", default=8, type=int,
                   help="native patch size; must be 8 for DINO ViT-B/8")
    p.add_argument("--roi-dilate", default=2, type=int,
                   help="dilate the annotation RoI by N patches for context")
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


def load_points(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(points[N,3], raw_rows or None)``."""
    suffix = path.suffix.lower()
    if suffix in {".pcd", ".ply"}:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from point_rgb_transpose import read_pointcloud

        points, _, _ = read_pointcloud(path)
        return points, None
    if suffix in {".txt", ".xyz"}:
        first = path.open("r", encoding="utf-8", errors="ignore").readline()
        skip = 1 if first.lstrip().startswith("//") else 0
        raw = np.loadtxt(str(path), skiprows=skip)
        if raw.ndim == 1:
            raw = raw[None, :]
        return raw[:, :3], raw
    if suffix == ".npy":
        arr = np.load(path)
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr[:, :3], None
    raise ValueError(f"unsupported point cloud format: {path.suffix}")


def load_sources(args) -> tuple[np.ndarray, np.ndarray]:
    points, raw = load_points(Path(args.points))

    if args.labels:
        label_path = Path(args.labels)
        if label_path.suffix == ".npy":
            src = np.load(label_path).reshape(-1)
        else:
            table = np.loadtxt(str(label_path), skiprows=1)
            if table.ndim == 1:
                table = table[None, :]
            if table.shape[0] != points.shape[0]:
                raise ValueError(
                    f"label file has {table.shape[0]} rows, points has "
                    f"{points.shape[0]}"
                )
            src = table[:, args.label_column]
    elif raw is not None and raw.shape[1] > args.label_column:
        src = raw[:, args.label_column]
    else:
        raise ValueError(
            "no per-point labels found: pass --labels or a point file with a "
            "classification column"
        )

    if src.shape[0] != points.shape[0]:
        raise ValueError(
            f"points ({points.shape[0]}) and labels ({src.shape[0]}) differ"
        )
    return points, src


def project_points(args, points: np.ndarray, width: int, height: int):
    """Project 3D scan-head points into native raw RGB pixels."""
    if args.calib:
        if not args.calib_map:
            raise ValueError("--calib-map is required together with --calib")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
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


def rasterise_point_labels(
    uv: np.ndarray,
    labels: np.ndarray,
    width: int,
    height: int,
    cfg,
) -> np.ndarray:
    """Splat per-point class ids at native pixel resolution."""
    label_map = np.zeros(height * width, dtype=np.uint8)
    u = np.floor(uv[:, 0]).astype(np.int64)
    v = np.floor(uv[:, 1]).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    pix = v * width + u

    for cdef in cfg.sorted_by_priority():
        if cdef.id == 0:
            continue
        sel = inside & (labels == cdef.id)
        if bool(sel.any()):
            label_map[pix[sel]] = cdef.id
    return label_map.reshape(height, width)


def merge_labels(pt_label: np.ndarray, img_label: np.ndarray) -> np.ndarray:
    """Union label: dense image polygons + fine point labels on top.

    Image polygons are the dense base.  Point-labelled foreground overwrites
    that base (so fine defects survive), and point-only classes (classes with
    no image polygon at all) get a 3x3 dilation to avoid single-pixel GT.
    """
    label = img_label.copy()

    point_fg = pt_label > 0
    label[point_fg] = pt_label[point_fg]

    image_classes = np.unique(img_label)
    point_classes = np.unique(pt_label[point_fg])
    point_only = [int(c) for c in point_classes if int(c) not in image_classes]
    if point_only:
        import cv2

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for cid in point_only:
            mask = (pt_label == cid).astype(np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)
            label[mask > 0] = cid
    return label


def warn_unknown_point_values(src: np.ndarray, cfg) -> None:
    known = np.array(sorted(cfg.point_value_map), dtype=np.float64)
    values = np.unique(np.asarray(src, dtype=np.float64))
    unknown = [float(v) for v in values if not np.isclose(v, known).any()]
    if unknown:
        warnings.warn(
            f"point Classification values not in point_value_map are mapped "
            f"to background 0: {unknown}",
            RuntimeWarning,
        )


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

    points, src = load_sources(args)
    warn_unknown_point_values(src, cfg)
    point_labels = cfg.map_point_values(src)

    uv, in_image, mode = project_points(args, points, width, height)
    keep = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1]) & in_image
    points_v = points[keep]
    uv_v = uv[keep]
    labels_v = point_labels[keep]

    rgb.save(out_dir / "rgb.png")

    if args.labelme:
        img_label = render_labelme(
            args.labelme, width, height, (width, height), cfg
        )
    else:
        img_label = np.zeros((height, width), dtype=np.uint8)
    Image.fromarray(img_label, mode="L").save(out_dir / "img_label.png")

    pt_label = rasterise_point_labels(
        uv_v, labels_v, width, height, cfg
    )
    Image.fromarray(pt_label, mode="L").save(out_dir / "pt_label.png")

    label = merge_labels(pt_label, img_label)
    Image.fromarray(label, mode="L").save(out_dir / "label.png")

    roi = build_roi(
        img_label,
        uv_v,
        labels_v,
        height,
        width,
        patch_size=args.patch_size,
        dilate=args.roi_dilate,
    )
    rois = build_instance_roi(
        img_label,
        uv_v,
        labels_v,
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
        roi_dilate=np.int32(args.roi_dilate),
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
        roi_dilate=np.int32(args.roi_dilate),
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
