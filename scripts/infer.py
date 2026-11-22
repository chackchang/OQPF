"""Single-frame inference with the label-filtered / grouped OQ-PF encoder.

Inference follows the project spec:

* point cloud -> :func:`oqpf.grouping.height_bead_mask` (height above the fitted
  base plane) -> ``label = 1``;
* RGB -> a YOLO bead-ROI provider (reserved, see
  :class:`oqpf.grouping.YoloBeadMaskProvider`) -> ``label = 1``;
* the two masks are combined with the union rule and only the union patches go
  through the neighbourhood interaction and the shared/private decomposition.

No temporal information is used: each frame is processed independently.

Example
-------
    python scripts/infer.py --checkpoint checkpoints/oqpf/best.pt \
        --sample-dir datasets/waam/val/frame_0001 --out pred.png

If ``--yolo-weights`` is omitted the point-cloud height mask is mirrored to the
image side; the union rule then keeps every point-side bead patch, which is the
specified fallback.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes
from oqpf.grouping import YoloBeadMaskProvider, height_bead_mask

import train as train_mod


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OQ-PF single-frame inference")
    p.add_argument("--checkpoint", required=True, type=str)
    p.add_argument("--sample-dir", required=True, type=str,
                   help="sample directory: native rgb.png/points.npz or legacy rgb/xyz")
    p.add_argument("--out", default="", type=str,
                   help="output label PNG (default: <sample-dir>/pred.png)")
    p.add_argument("--yolo-weights", default="", type=str,
                   help="optional YOLO bead-segmentation weights")
    p.add_argument("--classes", default=str(CLASSES_PATH), type=str,
                   help="class definition YAML (names/ids for the output)")
    p.add_argument("--device", default="cuda", type=str)
    p.add_argument("--morph-kernel", default=9, type=int,
                   help="ellipse kernel for defect post-processing; 0 disables")
    p.add_argument("--morph-iterations", default=1, type=int)
    p.add_argument("--morph-classes", nargs="+", type=int, default=[2],
                   help="class ids to morphology-close after stitching")
    return p


def postprocess_defects(canvas: np.ndarray, class_ids, kernel_size: int,
                        iterations: int = 1) -> np.ndarray:
    """Morphological close on selected classes after native-canvas stitching."""
    if kernel_size <= 0 or not class_ids:
        return canvas
    import cv2

    out = canvas.copy()
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (int(kernel_size), int(kernel_size))
    )
    for cid in class_ids:
        mask = (canvas == int(cid)).astype(np.uint8)
        closed = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel, iterations=int(iterations)
        )
        out[closed > 0] = int(cid)
    return out


def _find(directory: Path, stem: str, exts):
    for ext in exts:
        path = directory / f"{stem}{ext}"
        if path.exists():
            return path
    return None


def load_sample(directory: Path, image_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    from torchvision import transforms

    rgb_path = _find(directory, "rgb", (".png", ".jpg", ".jpeg"))
    xyz_path = _find(directory, "xyz", (".npy", ".tif", ".tiff"))
    if rgb_path is None:
        raise FileNotFoundError(f"no rgb file in {directory}")
    if xyz_path is None:
        raise FileNotFoundError(f"no xyz file in {directory}")

    rgb = Image.open(rgb_path).convert("RGB")
    rgb = rgb.resize((image_size, image_size), Image.BICUBIC)
    rgb_t = transforms.ToTensor()(rgb)
    rgb_t = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )(rgb_t)

    if xyz_path.suffix == ".npy":
        pc = np.load(xyz_path)
    else:
        from dataset.mvtec3d_util import read_tiff_organized_pc

        pc = read_tiff_organized_pc(str(xyz_path))
    if pc.ndim != 3:
        raise ValueError(f"xyz must be [H,W,3], got {pc.shape}")
    if pc.shape[0] == 3 and pc.shape[-1] != 3:
        pc = np.transpose(pc, (1, 2, 0))
    pc_t = torch.from_numpy(pc).permute(2, 0, 1).float().contiguous()
    return rgb_t, pc_t


def _fill_missing_args(args: argparse.Namespace,
                       num_classes: int) -> argparse.Namespace:
    defaults = {
        "native": False,
        "patch_size": 8,
        "roi_dilate": 2,
        "max_tokens": 8192,
        "max_points": 32768,
        "batch_size": 1,
        "roi_mode": "per_instance",
        "roi_class": 1,
        "point_include_background": False,
        "local_radius": 1,
        "local_radius_rgb": 1,
        "local_radius_point": 2,
        "quality_radius": 1,
        "point_norm": "axis",
        "pt_use_fused": True,
        "pt_balance_ratio": 1.0,
        "pt_rare_classes": [2],
        "local_mode": "conv",
        "local_apply_rgb": True,
        "local_apply_point": True,
        "local_scale_init": 0.1,
        "grid": 28,
        "d": 256,
        "latent": 128,
        "vae_hidden": 128,
        "pt_knn": 8,
        "use_gate": False,
        "image_size": 224,
        "img_class_weights": None,
        "pt_class_weights": None,
        "num_classes": num_classes,
        "height_thresh_mm": 1.5,
        "use_label_masks": True,
        "ignore_background": True,
        "rgb_backbone": "vit_base_patch8_224_dino",
        "rgb_ckpt": "",
        "rgb_pretrained": True,
        "xyz_backbone": "Point_MAE",
        "group_size": 128,
        "num_group": 1024,
        "point_ckpt": "checkpoints/pointmae_pretrain.pth",
        "point_pretrained": True,
        "finetune_point_blocks": 2,
        "finetune_point_stem": False,
    }
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    return args


def _native_roi(
    directory: Path, points: np.ndarray, uv: np.ndarray, labels: np.ndarray,
    height: int, width: int, patch_size: int, roi_dilate: int,
    height_thresh: float = 1.5,
):
    from dataset.native_roi import build_roi, points_to_tokens

    roi_path = directory / "roi.npz"
    if roi_path.is_file():
        roi = np.load(roi_path)
        coords = np.asarray(roi["coords"], dtype=np.int64)
        img_valid = np.asarray(roi["img_token_valid"], dtype=bool)
        pt_valid = np.asarray(roi["pt_token_valid"], dtype=bool)
        point_token = None
    else:
        # No ROI file: use the point-cloud height mask.
        from oqpf.grouping import _fit_plane_ransac

        plane = _fit_plane_ransac(points)
        if plane is None:
            raise ValueError("cannot fit a base plane for the height RoI")
        normal, d = plane
        above = np.abs(points @ normal + d) > float(height_thresh)
        roi = build_roi(
            None, uv, above.astype(np.uint8), height, width,
            patch_size=patch_size, dilate=roi_dilate,
        )
        coords = roi["coords"]
        img_valid = roi["img_token_valid"]
        pt_valid = roi["pt_token_valid"]
        point_token = roi["point_token"]

    if coords.size == 0:
        return coords, img_valid, pt_valid, np.zeros(len(uv), dtype=np.int64)
    if point_token is None:
        point_token = points_to_tokens(
            uv, labels, coords, height, width, patch_size
        )
    return coords, img_valid, pt_valid, point_token


def _native_infer_old(
    cli, model_args, device, cfg, extractor, adapter, fusion, directory,
):
    from dataset.native_roi import points_to_tokens

    meta_path = directory / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        rgb_tmp = Image.open(directory / "rgb.png")
        p = int(getattr(model_args, "patch_size", 8))
        h, w = rgb_tmp.height, rgb_tmp.width
        meta = {"height": h, "width": w, "patch_size": p,
                "grid": [h // p, w // p]}
    h, w = int(meta["height"]), int(meta["width"])
    p = int(meta.get("patch_size", getattr(model_args, "patch_size", 8)))

    points_npz = np.load(directory / "points.npz")
    xyz = np.asarray(points_npz["xyz"], dtype=np.float32).reshape(-1, 3)
    uv = np.asarray(points_npz["uv"], dtype=np.float64).reshape(-1, 2)
    labels = np.asarray(points_npz["label"], dtype=np.uint8).reshape(-1)

    coords, img_valid, pt_valid, point_token = _native_roi(
        directory, xyz, uv, labels, h, w, p,
        int(getattr(model_args, "roi_dilate", 2)),
        float(getattr(model_args, "height_thresh_mm", 1.5)),
    )
    if len(coords) == 0:
        out_path = Path(cli.out) if cli.out else directory / "pred.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((h, w), dtype=np.uint8), mode="L").save(
            out_path
        )
        print(f"[infer] no RoI; saved blank {out_path}")
        return

    max_tokens = int(getattr(model_args, "max_tokens", 8192))
    if len(coords) > max_tokens:
        rng = np.random.default_rng(0)
        fg = np.nonzero(img_valid | pt_valid)[0]
        bg = np.nonzero(~(img_valid | pt_valid))[0]
        if len(fg) > max_tokens:
            keep_idx = np.sort(rng.choice(fg, max_tokens, replace=False))
        else:
            fill = bg if len(bg) <= max_tokens - len(fg) else rng.choice(
                bg, max_tokens - len(fg), replace=False
            )
            keep_idx = np.sort(np.concatenate([fg, fill]))
        coords = coords[keep_idx]
        img_valid = img_valid[keep_idx]
        pt_valid = pt_valid[keep_idx]
        point_token = points_to_tokens(
            uv, labels, coords, h, w, p
        )
    keep = point_token >= 0
    xyz = xyz[keep]
    uv = uv[keep]
    labels = labels[keep]
    point_token = point_token[keep]

    max_points = int(getattr(model_args, "max_points", 8192))
    if len(xyz) > max_points:
        rng = np.random.default_rng(0)
        fg = np.nonzero(labels > 0)[0]
        bg = np.nonzero(labels == 0)[0]
        if len(fg) > max_points:
            keep_idx = np.sort(rng.choice(fg, max_points, replace=False))
        else:
            fill = bg if len(bg) <= max_points - len(fg) else rng.choice(
                bg, max_points - len(fg), replace=False
            )
            keep_idx = np.sort(np.concatenate([fg, fill]))
        xyz, uv, labels, point_token = (
            xyz[keep_idx], uv[keep_idx], labels[keep_idx],
            point_token[keep_idx],
        )

    rgb = np.asarray(Image.open(directory / "rgb.png").convert("RGB"))
    ys = coords[:, 0] * p
    xs = coords[:, 1] * p
    yi = ys[:, None, None] + np.arange(p)[None, :, None]
    xi = xs[:, None, None] + np.arange(p)[None, None, :]
    patches = rgb[yi, xi].astype(np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    patches = (patches - mean) / std
    patches = np.transpose(patches, (0, 3, 1, 2)).copy()

    to = lambda x: torch.from_numpy(x).unsqueeze(0).to(device)
    rgb_t = to(patches)
    coords_t = to(coords.astype(np.int64))
    token_mask = torch.ones((1, len(coords)), dtype=torch.bool, device=device)
    point_t = torch.from_numpy(xyz).unsqueeze(0).to(device)
    uv_t = torch.from_numpy(uv.astype(np.float32)).unsqueeze(0).to(device)
    ptok_t = torch.from_numpy(point_token.astype(np.int64)).unsqueeze(0).to(device)
    plab_t = torch.from_numpy(labels.astype(np.int64)).unsqueeze(0).to(device)
    pval_t = (plab_t > 0)
    img_valid_t = torch.from_numpy(img_valid).unsqueeze(0).to(device)
    pt_valid_t = torch.from_numpy(pt_valid).unsqueeze(0).to(device)

    ppp = torch.tensor(
        [float(meta.get("points", len(xyz))) / float(max(h * w, 1))]
    )
    patches_out = adapter(
        rgb_t, coords_t, token_mask, [point_t[0]], [uv_t[0]], [ptok_t[0]],
        [plab_t[0]], [pval_t[0]], img_valid_t, pt_valid_t,
        points_per_pixel=ppp,
    )
    out = fusion(
        patches_out["rgb_tokens"],
        patches_out["pt_tokens"],
        patches_out["patch_coords"],
        patches_out["token_mask"],
        patches_out["token_has_point"],
        patches_out["grid_size"],
        quality=patches_out["s_P"],
        point_feat=patches_out["point_feat"],
        point_xyz=patches_out["point_xyz"],
        point_token=patches_out["point_token"],
        point_valid=patches_out["point_valid"],
        sample=False,
    )

    pred_tok = out["img_logits"][0].argmax(1).cpu().numpy().astype(np.uint8)
    canvas = np.zeros((h, w), dtype=np.uint8)
    for i, (gy, gx) in enumerate(coords):
        canvas[gy * p:(gy + 1) * p, gx * p:(gx + 1) * p] = pred_tok[i]

    out_path = Path(cli.out) if cli.out else directory / "pred.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="L").save(out_path)
    names = ", ".join(f"{c.id}={c.name}" for c in cfg.sorted_by_priority())
    print(
        f"[infer] saved {out_path} ({w}x{h}, tokens={len(coords)}, "
        f"points={len(xyz)}; classes: {names})"
    )


def _cap_roi(coords, img_valid, pt_valid, point_token, xyz, uv, labels,
             h, w, p, max_tokens, max_points):
    from dataset.native_roi import points_to_tokens

    if len(coords) > max_tokens:
        rng = np.random.default_rng(0)
        fg = np.nonzero(img_valid | pt_valid)[0]
        bg = np.nonzero(~(img_valid | pt_valid))[0]
        if len(fg) > max_tokens:
            keep = np.sort(rng.choice(fg, max_tokens, replace=False))
        else:
            fill = bg if len(bg) <= max_tokens - len(fg) else rng.choice(
                bg, max_tokens - len(fg), replace=False
            )
            keep = np.sort(np.concatenate([fg, fill]))
        coords = coords[keep]
        img_valid = img_valid[keep]
        pt_valid = pt_valid[keep]
        point_token = points_to_tokens(uv, labels, coords, h, w, p)

    keep = point_token >= 0
    xyz = xyz[keep]
    uv = uv[keep]
    labels = labels[keep]
    point_token = point_token[keep]
    if len(xyz) > max_points:
        rng = np.random.default_rng(1)
        fg = np.nonzero(labels > 0)[0]
        bg = np.nonzero(labels == 0)[0]
        if len(fg) > max_points:
            keep = np.sort(rng.choice(fg, max_points, replace=False))
        else:
            fill = bg if len(bg) <= max_points - len(fg) else rng.choice(
                bg, max_points - len(fg), replace=False
            )
            keep = np.sort(np.concatenate([fg, fill]))
        xyz, uv, labels, point_token = (
            xyz[keep], uv[keep], labels[keep], point_token[keep]
        )
    if point_token.size and int(point_token.max()) >= len(coords):
        raise AssertionError("point_token out of range")
    return coords, img_valid, pt_valid, point_token, xyz, uv, labels


def _run_native_roi(
    coords, img_valid, pt_valid, point_token, xyz, uv, labels,
    rgb, meta, model_args, device, adapter, fusion, p,
):
    from dataset.native_roi import points_to_tokens

    h, w = int(meta["height"]), int(meta["width"])
    max_tokens = int(getattr(model_args, "max_tokens", 8192))
    max_points = int(getattr(model_args, "max_points", 32768))
    coords, img_valid, pt_valid, point_token, xyz, uv, labels = _cap_roi(
        coords, img_valid, pt_valid, point_token, xyz, uv, labels,
        h, w, p, max_tokens, max_points,
    )
    if len(coords) == 0:
        return None

    ys = coords[:, 0] * p
    xs = coords[:, 1] * p
    yi = ys[:, None, None] + np.arange(p)[None, :, None]
    xi = xs[:, None, None] + np.arange(p)[None, None, :]
    patches = rgb[yi, xi].astype(np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    patches = (patches - mean) / std
    patches = np.transpose(patches, (0, 3, 1, 2)).copy()

    to = lambda x: torch.from_numpy(x).unsqueeze(0).to(device)
    rgb_t = to(patches)
    coords_t = to(coords.astype(np.int64))
    token_mask = torch.ones((1, len(coords)), dtype=torch.bool, device=device)
    point_t = torch.from_numpy(xyz).unsqueeze(0).to(device)
    uv_t = torch.from_numpy(uv.astype(np.float32)).unsqueeze(0).to(device)
    ptok_t = torch.from_numpy(point_token.astype(np.int64)).unsqueeze(0).to(device)
    plab_t = torch.from_numpy(labels.astype(np.int64)).unsqueeze(0).to(device)
    if getattr(model_args, "point_include_background", False):
        pval_t = torch.ones_like(plab_t, dtype=torch.bool)
    else:
        pval_t = plab_t > 0
    img_valid_t = torch.from_numpy(img_valid).unsqueeze(0).to(device)
    pt_valid_t = torch.from_numpy(pt_valid).unsqueeze(0).to(device)
    ppp = torch.tensor(
        [float(meta.get("points", len(xyz))) / float(max(h * w, 1))]
    )
    patches_out = adapter(
        rgb_t, coords_t, token_mask, [point_t[0]], [uv_t[0]], [ptok_t[0]],
        [plab_t[0]], [pval_t[0]], img_valid_t, pt_valid_t,
        points_per_pixel=ppp,
    )
    out = fusion(
        patches_out["rgb_tokens"],
        patches_out["pt_tokens"],
        patches_out["patch_coords"],
        patches_out["token_mask"],
        patches_out["token_has_point"],
        patches_out["grid_size"],
        quality=patches_out["s_P"],
        point_feat=patches_out["point_feat"],
        point_xyz=patches_out["point_xyz"],
        point_token=patches_out["point_token"],
        point_valid=patches_out["point_valid"],
        sample=False,
    )
    pred = out["img_logits"][0].argmax(0).cpu().numpy().astype(np.uint8)
    box = out["roi_boxes"][0].cpu().numpy().astype(np.int64)
    return box, pred


def _native_infer(
    cli, model_args, device, cfg, extractor, adapter, fusion, directory,
):
    from dataset.native_roi import points_to_tokens

    meta_path = directory / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        rgb_tmp = Image.open(directory / "rgb.png")
        p = int(getattr(model_args, "patch_size", 8))
        meta = {"height": rgb_tmp.height, "width": rgb_tmp.width,
                "patch_size": p, "grid": [rgb_tmp.height // p,
                                          rgb_tmp.width // p]}
    h, w = int(meta["height"]), int(meta["width"])
    p = int(meta.get("patch_size", getattr(model_args, "patch_size", 8)))
    rgb = np.asarray(Image.open(directory / "rgb.png").convert("RGB"))

    points_npz = np.load(directory / "points.npz")
    xyz = np.asarray(points_npz["xyz"], dtype=np.float32).reshape(-1, 3)
    uv = np.asarray(points_npz["uv"], dtype=np.float64).reshape(-1, 2)
    labels = np.asarray(points_npz["label"], dtype=np.uint8).reshape(-1)

    rois_path = directory / "rois.npz"
    roi_sets = []
    roi_mode = str(getattr(model_args, "roi_mode", "per_instance"))
    if roi_mode == "per_instance" and rois_path.is_file():
        rois = np.load(rois_path)
        coords_all = np.asarray(rois["coords"], dtype=np.int64)
        token_roi = np.asarray(rois["token_roi"], dtype=np.int64)
        img_all = np.asarray(rois["img_token_valid"], dtype=bool)
        pt_all = np.asarray(rois["pt_token_valid"], dtype=bool)
        old = (
            np.asarray(points_npz["point_token"], dtype=np.int64)
            if "point_token" in points_npz else None
        )
        for rid in np.unique(token_roi).tolist():
            sel = np.nonzero(token_roi == rid)[0]
            coords = coords_all[sel]
            if old is not None:
                remap = np.full(len(coords_all), -1, dtype=np.int64)
                remap[sel] = np.arange(len(sel), dtype=np.int64)
                point_token = np.full_like(old, -1)
                has = old >= 0
                point_token[has] = remap[old[has]]
            else:
                point_token = points_to_tokens(
                    uv, labels, coords, h, w, p
                )
            roi_sets.append((
                int(rid), coords, img_all[sel], pt_all[sel], point_token,
            ))
    else:
        coords, img_valid, pt_valid, point_token = _native_roi(
            directory, xyz, uv, labels, h, w, p,
            int(getattr(model_args, "roi_dilate", 2)),
            float(getattr(model_args, "height_thresh_mm", 1.5)),
        )
        roi_sets.append((None, coords, img_valid, pt_valid, point_token))

    canvas = np.zeros((h, w), dtype=np.uint8)
    n_done = 0
    for rid, coords, img_valid, pt_valid, point_token in roi_sets:
        if len(coords) == 0:
            continue
        res = _run_native_roi(
            coords, img_valid, pt_valid, point_token, xyz, uv, labels,
            rgb, meta, model_args, device, adapter, fusion, p,
        )
        if res is None:
            continue
        box, pred_dense = res
        y0, x0, bh, bw = [int(v) for v in box]
        rh, rw = bh * p, bw * p
        canvas[y0 * p:y0 * p + rh, x0 * p:x0 * p + rw] = (
            pred_dense[:rh, :rw]
        )
        n_done += 1

    canvas = postprocess_defects(
        canvas, getattr(cli, "morph_classes", [2]),
        int(getattr(cli, "morph_kernel", 9)),
        int(getattr(cli, "morph_iterations", 1)),
    )

    out_path = Path(cli.out) if cli.out else directory / "pred.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="L").save(out_path)
    names = ", ".join(f"{c.id}={c.name}" for c in cfg.sorted_by_priority())
    print(
        f"[infer] saved {out_path} ({w}x{h}, rois={n_done}; classes: {names})"
    )


@torch.no_grad()
def main() -> None:
    cli = build_parser().parse_args()
    sample_dir = Path(cli.sample_dir)

    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, falling back to CPU")
        cli.device = "cpu"
    device = torch.device(cli.device)

    cfg = load_classes(cli.classes)
    ckpt = torch.load(cli.checkpoint, map_location="cpu")
    model_args = _fill_missing_args(
        argparse.Namespace(**ckpt.get("args", {})), cfg.num_classes
    )
    if int(model_args.num_classes) != cfg.num_classes:
        print(
            f"[warn] checkpoint has {model_args.num_classes} classes but "
            f"{cli.classes} defines {cfg.num_classes}; using the checkpoint's "
            f"output head"
        )
    model_args.device = cli.device
    model_args.sdk_lib_path = getattr(model_args, "sdk_lib_path", "")

    if getattr(model_args, "native", False):
        meta_path = sample_dir / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            rgb_tmp = Image.open(sample_dir / "rgb.png")
            p = int(getattr(model_args, "patch_size", 8))
            meta = {
                "height": rgb_tmp.height, "width": rgb_tmp.width,
                "patch_size": p, "grid": [rgb_tmp.height // p, rgb_tmp.width // p],
            }
        extractor, adapter, fusion, _ = train_mod.build_components_native(
            model_args, device, meta
        )
        train_mod.load_checkpoint(cli.checkpoint, extractor, fusion)
        _native_infer(
            cli, model_args, device, cfg, extractor, adapter, fusion,
            sample_dir,
        )
        return

    extractor, adapter, fusion, _ = train_mod.build_components(model_args, device)
    train_mod.load_checkpoint(cli.checkpoint, extractor, fusion)

    rgb, pc = load_sample(sample_dir, model_args.image_size)
    rgb = rgb.unsqueeze(0)
    pc = pc.unsqueeze(0)

    # ---- inference masks -------------------------------------------------- #
    pt_mask = height_bead_mask(
        pc, height_thresh=model_args.height_thresh_mm
    ).to(device)
    if cli.yolo_weights:
        provider = YoloBeadMaskProvider(cli.yolo_weights, device=cli.device)
        img_mask = provider(rgb).to(device)
    else:
        # Mirror the point mask to the image grid so the union rule keeps every
        # point-side bead patch.  Replace with a real YOLO provider when ready.
        img_mask = (
            F.interpolate(
                pt_mask.float(),
                size=(model_args.image_size, model_args.image_size),
                mode="nearest",
            )
            > 0.5
        ).to(device)

    patches = adapter(
        rgb, pc, img_ann=img_mask, pt_ann=pt_mask, mode="infer"
    )
    out = fusion(
        patches["rgb_patch"].to(device),
        patches["pt_patch"].to(device),
        patches["point_patch_idx"].to(device),
        h4=model_args.grid,
        w4=model_args.grid,
        img_size=model_args.image_size,
        quality=patches["s_P"].to(device),
        point_feat=patches["point_feat"].to(device),
        point_grid=patches["point_grid"].to(device),
        point_xyz=patches["point_xyz"].to(device),
        sample=False,
        patch_valid=patches["union_patch"].to(device),
        point_valid=patches["point_valid"].to(device),
    )

    pred = out["img_logits"].argmax(1)[0].cpu().numpy().astype(np.uint8)
    out_path = Path(cli.out) if cli.out else sample_dir / "pred.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred, mode="L").save(out_path)
    names = ", ".join(
        f"{cdef.id}={cdef.name}" for cdef in cfg.sorted_by_priority()
    )
    print(f"[infer] saved {out_path}  (classes: {names})")


if __name__ == "__main__":
    main()
