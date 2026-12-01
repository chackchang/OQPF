"""Visualise per-instance bead ROIs as a simulated YOLO instance detection.

Each connected bead component in the annotation is one instance; ``rois.npz``
stores the patch-level ``token_roi`` map.  This script renders that instance
map at native resolution with a distinct colour and ID per instance, which is
the same information a YOLO instance-segmentation model would supply.

Example::

    python utils/visualize_instances.py \
        --sample-dir datasets/waam_test/frame_001 \
        --out-dir checkpoints/oqpf_labelme_dy/test_frame_001
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Visualise per-instance bead ROIs")
    p.add_argument("--sample-dir", required=True)
    p.add_argument("--out-dir", default="")
    p.add_argument("--alpha", default=0.55, type=float)
    p.add_argument("--name", default="yolo_instances")
    p.add_argument("--display-width", default=1100, type=int)
    return p


def palette(n: int) -> np.ndarray:
    """Distinct, high-contrast colours (avoid near-black background)."""
    base = np.array([
        [230, 57, 70],    # red
        [29, 185, 84],    # green
        [0, 119, 255],    # blue
        [255, 165, 0],    # orange
        [155, 89, 182],   # purple
        [0, 200, 200],    # cyan
        [240, 220, 60],   # yellow
        [255, 105, 180],  # pink
        [120, 200, 120],  # sage
        [200, 120, 60],   # brown
    ], dtype=np.uint8)
    out = np.zeros((n, 3), dtype=np.uint8)
    for i in range(n):
        out[i] = base[i % len(base)]
    return out


def down(image: np.ndarray, width: int) -> np.ndarray:
    if width <= 0 or image.shape[1] <= width:
        return image
    h = max(1, round(image.shape[0] * width / image.shape[1]))
    mode = Image.BILINEAR if image.ndim == 3 else Image.NEAREST
    return np.asarray(Image.fromarray(image).resize((width, h), mode))


def main() -> None:
    args = build_parser().parse_args()
    sample = Path(args.sample_dir)
    out = Path(args.out_dir) if args.out_dir else sample
    out.mkdir(parents=True, exist_ok=True)

    rgb = np.asarray(Image.open(sample / "rgb.png").convert("RGB"))
    h, w = rgb.shape[:2]
    rois = np.load(sample / "rois.npz")
    coords = np.asarray(rois["coords"], dtype=np.int64)      # [N,2] (gy,gx)
    token_roi = np.asarray(rois["token_roi"], dtype=np.int64)
    roi_ids = np.asarray(rois["roi_ids"], dtype=np.int64)
    p = int(np.asarray(rois["patch_size"]))
    gy, gx = [int(v) for v in np.asarray(rois["grid"])]

    inst_patch = np.full((gy, gx), -1, dtype=np.int32)
    inst_patch[coords[:, 0], coords[:, 1]] = token_roi

    # Nearest-neighbour upsample to native pixels.
    inst_full = inst_patch.repeat(p, axis=0).repeat(p, axis=1)[:h, :w]
    colors = palette(len(roi_ids))
    color_full = np.zeros((h, w, 3), dtype=np.uint8)
    valid = inst_full >= 0
    color_full[valid] = colors[inst_full[valid] % len(colors)]

    overlay = (
        rgb.astype(np.float32) * (1.0 - args.alpha)
        + color_full.astype(np.float32) * args.alpha
    ).clip(0, 255).astype(np.uint8)
    overlay[~valid] = rgb[~valid]

    # Draw instance ids at component centroids.
    canvas = Image.fromarray(overlay)
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 64)
    except OSError:
        font = ImageFont.load_default()
    for rid in roi_ids.tolist():
        ys, xs = np.nonzero(inst_full == rid)
        if len(ys) == 0:
            continue
        cy, cx = int(ys.mean()), int(xs.mean())
        label = f"#{rid}"
        tw = draw.textlength(label, font=font)
        draw.rectangle(
            [cx - tw / 2 - 8, cy - 34, cx + tw / 2 + 8, cy + 32],
            fill=(0, 0, 0),
        )
        draw.text((cx - tw / 2, cy - 32), label,
                  fill=(255, 255, 255), font=font)

    canvas.save(out / f"{args.name}_overlay.png")
    Image.fromarray(color_full).save(out / f"{args.name}_color.png")
    id_map = np.where(inst_full >= 0, inst_full, 255).astype(np.uint8)
    Image.fromarray(id_map, mode="L").save(out / f"{args.name}_ids.png")
    overlay = np.asarray(canvas)

    # RGB | instance overlay side-by-side preview.
    left = down(rgb, args.display_width)
    right = down(overlay, args.display_width)
    sep = np.full((left.shape[0], 10, 3), 255, dtype=np.uint8)
    Image.fromarray(np.concatenate([left, sep, right], axis=1)).save(
        out / f"{args.name}_preview.png"
    )
    print(
        f"[inst] {sample.name}: {len(roi_ids)} instances, "
        f"patches={int(valid.sum())}, saved {out}"
    )


if __name__ == "__main__":
    main()