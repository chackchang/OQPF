"""Single-frame inference for the native 8x8 OQ-PF pipeline.

Each bead ROI in ``rois.npz`` is run independently and stitched back into the
native RGB canvas.  No temporal information is used.

Example
-------
    python scripts/infer.py --checkpoint checkpoints/oqpf_v8/best.pt \
        --sample-dir datasets/waam_official/val/frame_0019 --out pred.png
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
from PIL import Image

from dataset.classes import DEFAULT_PATH as CLASSES_PATH, load_classes

import train as train_mod



def _parse_min_area_map(value: str) -> dict[int, int]:
    """Parse ``"2:320,3:80,4:100"`` into ``{2:320,3:80,4:100}``."""
    out: dict[int, int] = {}
    if value is None or str(value).strip() == "":
        return out
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise argparse.ArgumentTypeError(
                f"expected class:area, got '{item}'"
            )
        cls, area = item.split(":", 1)
        try:
            out[int(cls)] = int(area)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"expected integer class:area, got '{item}'"
            ) from exc
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OQ-PF single-frame inference")
    p.add_argument("--checkpoint", required=True, type=str)
    p.add_argument("--sample-dir", required=True, type=str,
                   help="native sample directory (rgb.png/points.npz/rois.npz)")
    p.add_argument("--out", default="", type=str,
                   help="output label PNG (default: <sample-dir>/pred.png)")
    p.add_argument("--classes", default=str(CLASSES_PATH), type=str,
                   help="class definition YAML (names/ids for the output)")
    p.add_argument("--device", default="cuda", type=str)
    p.add_argument("--morph-kernel", default=9, type=int,
                   help="ellipse kernel for defect post-processing; 0 disables")
    p.add_argument("--morph-iterations", default=1, type=int)
    p.add_argument("--morph-classes", nargs="+", type=int, default=[1, 2],
                   help="class ids to morphology-close after stitching")
    p.add_argument("--suppress-border-defect-px", default=0, type=int,
                   help="reassign defect classes (id>=2) within N px of "
                        "the foreground border back to bead (id=1); the "
                        "band is the outer N px of the bead/bank-foot "
                        "transition. 0 disables (default); 28 px was "
                        "validated on 3120x4096 captures.")
    p.add_argument("--defect-conf-thresh", default=0.50, type=float,
                   help="minimum softmax confidence for class>=2 defects; "
                        "low-confidence defects fall back to background/bead")
    p.add_argument("--require-pt-confirm",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="on high-quality point regions, require the point "
                        "head to confirm image defects")
    p.add_argument("--min-defect-area", default=120, type=int,
                   help="fallback minimum component area for defect classes "
                        "not listed in --min-area-by-class")
    p.add_argument("--min-area-by-class",
                   default="2:320,3:80,4:100",
                   type=_parse_min_area_map,
                   help="class-aware minimum component areas, e.g. "
                        "'2:320,3:80,4:100'; empty string disables")
    p.add_argument("--num-samples", default=4, type=int,
                   help="prior style samples per ROI (MC uncertainty)")
    p.add_argument("--use-pt-feat", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="override checkpoint pt_feat skip setting")
    p.add_argument("--use-style", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="override checkpoint Style-CVAE setting")
    p.add_argument("--seed", default=-1, type=int,
                   help="random seed for style sampling; negative disables")
    p.add_argument("--out-yolo-vis", default="", type=str,
                   help="optional output path: draw YOLO-style boxes with "
                        "mean softmax confidence and point weight for every "
                        "defect component (id >= 2)")
    return p


def postprocess_defects(canvas: np.ndarray, class_ids, kernel_size: int,
                        iterations: int = 1,
                        suppress_border_px: int = 0,
                        min_defect_area: int = 0,
                        min_area_by_class: dict[int, int] | None = None,
                        ) -> np.ndarray:
    """Morphology close + optional border-defect suppression.

    ``suppress_border_px`` changes no model forward pass: after stitching,
    the foreground is eroded by N px to get the bead core; defect pixels
    (id >= 2) inside the N-px outer band are reassigned to bead (id = 1).
    This removes bank-foot false positives while keeping the bead outline.
    """
    out = canvas.copy()
    if kernel_size > 0 and class_ids:
        import cv2

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(kernel_size), int(kernel_size))
        )
        for cid in class_ids:
            mask = (out == int(cid)).astype(np.uint8)
            closed = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, kernel, iterations=int(iterations)
            )
            if int(cid) == 1:
                out[(closed > 0) & (out == 0)] = 1
            else:
                out[closed > 0] = int(cid)

    px = int(suppress_border_px)
    if px > 0:
        import cv2

        fg = (out > 0).astype(np.uint8)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)
        )
        core = cv2.erode(fg, kernel, iterations=1)
        border = (fg > 0) & (core == 0)
        out[border & (out >= 2)] = 1

    min_area = int(min_defect_area)
    area_map = {
        int(k): int(v) for k, v in (min_area_by_class or {}).items()
    }
    if min_area > 0 or any(v > 0 for v in area_map.values()):
        import cv2

        for cid in range(2, int(out.max()) + 1):
            threshold = int(area_map.get(cid, min_area))
            if threshold <= 0:
                continue
            mask = (out == cid).astype(np.uint8)
            if not bool(mask.any()):
                continue
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                mask, connectivity=8
            )
            for i in range(1, n):
                if int(stats[i, cv2.CC_STAT_AREA]) < threshold:
                    out[labels == i] = 1
    return out


YOLO_EN_NAMES = {
    2: "depression",
    3: "spatter",
    4: "lack_of_fusion",
}


def draw_yolo_visualization(
    canvas: np.ndarray,
    conf_canvas: np.ndarray,
    wp_canvas: np.ndarray,
    rgb: np.ndarray,
    cfg,
    out_path: str,
    alpha: float = 0.45,
    min_area: int = 64,
) -> int:
    """Draw YOLO-style boxes for each defect component (id >= 2).

    The base image is RGB + a translucent mask overlay; each component gets
    its bounding box, ``class mean_softmax_conf`` and the mean point
    weight ``w_P`` inside the component.  Returns the number of drawn boxes.
    """
    import cv2
    from PIL import Image as PILImage, ImageDraw, ImageFont

    lut = cfg.color_lut()
    color = lut[canvas]
    fg = canvas > 0
    overlay = rgb.astype(np.float32).copy()
    overlay[fg] = (
        overlay[fg] * (1.0 - alpha) + color[fg].astype(np.float32) * alpha
    )
    image = PILImage.fromarray(overlay.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
        small = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = small = ImageFont.load_default()

    def _inter(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy

    # Collect valid components, largest first so they claim space first.
    items = []
    for cid in range(2, int(cfg.num_classes)):
        mask = (canvas == int(cid)).astype(np.uint8)
        if not bool(mask.any()):
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        for i in range(1, n):
            x, y, w, h, area = [int(v) for v in stats[i]]
            if area < int(min_area):
                continue
            comp = labels == i
            mean_conf = float(conf_canvas[comp].mean())
            wp = wp_canvas[comp]
            mean_wp = (
                float(np.nanmean(wp)) if np.isfinite(wp).any() else float("nan")
            )
            items.append((area, int(cid), x, y, w, h, mean_conf, mean_wp))
    items.sort(key=lambda t: t[0], reverse=True)

    for _, cid, x, y, w, h, _, _ in items:
        col = tuple(int(v) for v in lut[cid])
        draw.rectangle([x, y, x + w - 1, y + h - 1], outline=col, width=5)

    placed = []
    n_boxes = 0
    for _, cid, x, y, w, h, mean_conf, mean_wp in items:
        col = tuple(int(v) for v in lut[cid])
        name = YOLO_EN_NAMES.get(cid, cfg.name_of(cid))
        text = f"{name} {mean_conf:.2f}"
        sub = f"wP {mean_wp:.2f}" if np.isfinite(mean_wp) else ""
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        if sub:
            sb = draw.textbbox((0, 0), sub, font=small)
            sw, sh = sb[2] - sb[0], sb[3] - sb[1]
        else:
            sw = sh = 0
        pad = 4
        bw = max(tw, sw) + 2 * pad
        bh = th + (sh + 3 if sub else 0) + 2 * pad

        candidates = [
            (x, y - bh), (x, y), (x, y + h),
            (x + w - bw, y - bh), (x + w - bw, y), (x + w - bw, y + h),
            (x - bw - 4, y), (x + w + 4, y),
        ]
        best, best_ov = None, None
        for cx, cy in candidates:
            cx = max(0, min(int(cx), image.width - bw))
            cy = max(0, min(int(cy), image.height - bh))
            rect = (cx, cy, cx + bw, cy + bh)
            ov = sum(_inter(r, rect) for r in placed)
            if best is None or ov < best_ov:
                best, best_ov = rect, ov
            if ov == 0:
                break
        lx, ly, _, _ = best
        placed.append(best)
        lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
        ink = (0, 0, 0) if lum > 160 else (255, 255, 255)
        draw.rectangle(best, fill=col)
        draw.text((lx + pad, ly + pad), text, fill=ink, font=font)
        if sub:
            draw.text(
                (lx + pad, ly + pad + th + 3), sub, fill=ink, font=small
            )
        n_boxes += 1

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print(f"[infer] saved YOLO-style vis {out} ({n_boxes} defect boxes)")
    return n_boxes


def _fill_missing_args(args: argparse.Namespace,
                       num_classes: int) -> argparse.Namespace:
    defaults = {
        "patch_size": 8,
        "roi_dilate": 2,
        "max_tokens": 8192,
        "max_points": 32768,
        "batch_size": 1,
        "roi_mode": "per_instance",
        "roi_class": 1,
        "point_include_background": False,
        "quality_radius": 1,
        "point_norm": "pca_fixed",
        "point_scale": [50.0, 50.0, 5.0],
        "style_dim": 32,
        "num_classes": num_classes,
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
    height: int, width: int, patch_size: int, roi_dilate: float,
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
        from dataset.native_roi import fit_base_plane

        plane = fit_base_plane(points)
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
    defect_conf_thresh: float = 0.75,
    require_pt_confirm: bool = False,
    num_samples: int = 1,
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
        pt_geom_tokens=patches_out["pt_geom_tokens"],
        quality=patches_out["s_P"],
        r_p=patches_out["r_P"],
        rgb_patches=patches_out["rgb_patches"],
        num_samples=int(num_samples),
        point_feat=patches_out["point_feat"],
        point_xyz=patches_out["point_xyz"],
        point_geom=patches_out["point_geom"],
        point_uv=patches_out["point_uv"],
        point_token=patches_out["point_token"],
        point_valid=patches_out["point_valid"],
        return_gate_maps=True,
    )
    logits = out["img_logits"][0]
    probs = torch.softmax(logits, dim=0)
    conf_map = probs.max(dim=0).values.cpu().numpy().astype(np.float32)
    box = out["roi_boxes"][0].cpu().numpy().astype(np.int64)

    # Real point-modality gate: full-resolution w1 from PureDualUNet.
    w_p = np.zeros(len(coords), dtype=np.float32)
    gates = out.get("roi_gates")
    if gates:
        gate = gates[0]
        if gate.dim() == 3:
            gate = gate[0]
        gate = gate.detach().cpu().numpy().astype(np.float32)
        y0, x0, bh, bw = [int(v) for v in box]
        for k, (gy, gx) in enumerate(np.asarray(coords, dtype=np.int64)):
            ly, lx = int(gy) - y0, int(gx) - x0
            if 0 <= ly < bh and 0 <= lx < bw:
                patch_gate = gate[ly * p:(ly + 1) * p, lx * p:(lx + 1) * p]
                if patch_gate.size:
                    w_p[k] = float(patch_gate.mean())

    pred_t = logits.argmax(0)
    conf = probs.gather(0, pred_t.unsqueeze(0)).squeeze(0).cpu().numpy()
    normal_logits = logits.clone()
    if normal_logits.shape[0] > 2:
        normal_logits[2:] = -1e4
    normal_pred = normal_logits.argmax(0).cpu().numpy().astype(np.uint8)
    pred = pred_t.cpu().numpy().astype(np.uint8)
    low_conf = (pred >= 2) & (conf < float(defect_conf_thresh))
    pred[low_conf] = normal_pred[low_conf]

    if require_pt_confirm:
        token_good = (
            patches_out["token_has_point"][0].bool()
            & (patches_out["s_P"][0].squeeze(-1) < 0.3)
        ).cpu().numpy()
        token_pt_defect = np.zeros(len(coords), dtype=bool)
        pt_logits = out.get("pt_logits")
        if pt_logits and len(pt_logits[0]):
            pl = pt_logits[0]
            if pl.dim() == 3:
                pl = pl[0]
            if pl.shape[0] > 0:
                pt_probs = torch.softmax(pl, dim=-1)
                pt_pred = pt_probs.argmax(-1)
                pt_conf = pt_probs.gather(
                    1, pt_pred.unsqueeze(-1)
                ).squeeze(-1)
                pt_normal_logits = pl.clone()
                if pt_normal_logits.shape[-1] > 2:
                    pt_normal_logits[:, 2:] = -1e4
                pt_normal_pred = pt_normal_logits.argmax(-1)
                pt_pred = torch.where(
                    (pt_pred >= 2) & (pt_conf < float(defect_conf_thresh)),
                    pt_normal_pred,
                    pt_pred,
                )
                tok = patches_out["point_token"][0].cpu().numpy().astype(np.int64)
                pp = pt_pred.cpu().numpy()
                valid = tok >= 0
                for k in np.unique(tok[valid]):
                    if np.any(pp[valid & (tok == k)] >= 2):
                        token_pt_defect[int(k)] = True

        y0, x0, bh, bw = [int(v) for v in box]
        for k, (gy, gx) in enumerate(np.asarray(coords, dtype=np.int64)):
            if not token_good[k] or token_pt_defect[k]:
                continue
            ly, lx = int(gy) - y0, int(gx) - x0
            if not (0 <= ly < bh and 0 <= lx < bw):
                continue
            ys, xs = ly * p, lx * p
            patch = pred[ys:ys + p, xs:xs + p]
            npatch = normal_pred[ys:ys + p, xs:xs + p]
            defect = patch >= 2
            patch[defect] = npatch[defect]

    return box, pred, conf_map, w_p, np.asarray(coords)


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
            float(getattr(model_args, "roi_dilate", 2)),
            float(getattr(model_args, "height_thresh_mm", 1.5)),
        )
        roi_sets.append((None, coords, img_valid, pt_valid, point_token))

    canvas = np.zeros((h, w), dtype=np.uint8)
    conf_canvas = np.zeros((h, w), dtype=np.float32)
    wp_canvas = np.full((h, w), np.nan, dtype=np.float32)
    n_done = 0
    for rid, coords, img_valid, pt_valid, point_token in roi_sets:
        if len(coords) == 0:
            continue
        res = _run_native_roi(
            coords, img_valid, pt_valid, point_token, xyz, uv, labels,
            rgb, meta, model_args, device, adapter, fusion, p,
            defect_conf_thresh=float(
                getattr(cli, "defect_conf_thresh", 0.75)
            ),
            require_pt_confirm=bool(
                getattr(cli, "require_pt_confirm", False)
            ),
            num_samples=int(getattr(cli, "num_samples", 1)),
        )
        if res is None:
            continue
        box, pred_dense, conf_dense, w_p, coords_used = res
        y0, x0, bh, bw = [int(v) for v in box]
        rh, rw = bh * p, bw * p
        canvas[y0 * p:y0 * p + rh, x0 * p:x0 * p + rw] = (
            pred_dense[:rh, :rw]
        )
        conf_canvas[y0 * p:y0 * p + rh, x0 * p:x0 * p + rw] = (
            conf_dense[:rh, :rw]
        )
        for k, (gy, gx) in enumerate(np.asarray(coords_used, dtype=np.int64)):
            wp_canvas[gy * p:(gy + 1) * p, gx * p:(gx + 1) * p] = w_p[k]
        n_done += 1

    canvas = postprocess_defects(
        canvas, getattr(cli, "morph_classes", [2]),
        int(getattr(cli, "morph_kernel", 9)),
        int(getattr(cli, "morph_iterations", 1)),
        int(getattr(cli, "suppress_border_defect_px", 0)),
        int(getattr(cli, "min_defect_area", 120)),
        getattr(cli, "min_area_by_class", None),
    )

    out_path = Path(cli.out) if cli.out else directory / "pred.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="L").save(out_path)
    names = ", ".join(f"{c.id}={c.name}" for c in cfg.sorted_by_priority())
    print(
        f"[infer] saved {out_path} ({w}x{h}, rois={n_done}; classes: {names})"
    )
    if getattr(cli, "out_yolo_vis", ""):
        vis_path = Path(cli.out_yolo_vis)
        np.save(vis_path.with_name(vis_path.stem + "_conf.npy"), conf_canvas)
        np.save(vis_path.with_name(vis_path.stem + "_wp.npy"), wp_canvas)
        draw_yolo_visualization(
            canvas, conf_canvas, wp_canvas, rgb, cfg, cli.out_yolo_vis
        )


@torch.no_grad()
def main() -> None:
    cli = build_parser().parse_args()
    sample_dir = Path(cli.sample_dir)

    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, falling back to CPU")
        cli.device = "cpu"
    device = torch.device(cli.device)
    if int(cli.seed) >= 0:
        torch.manual_seed(int(cli.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(cli.seed))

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
    if cli.use_pt_feat is not None:
        model_args.use_pt_feat = bool(cli.use_pt_feat)
    if cli.use_style is not None:
        model_args.use_style = bool(cli.use_style)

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
    train_mod.load_checkpoint(cli.checkpoint, extractor, fusion, adapter)
    extractor.eval()
    adapter.eval()
    fusion.eval()
    _native_infer(
        cli, model_args, device, cfg, extractor, adapter, fusion,
        sample_dir,
    )


if __name__ == "__main__":
    main()
