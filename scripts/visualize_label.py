"""Colorize integer label maps and overlay them on the RGB image.

``label.png`` stores class ids 0/1/2; in a normal image viewer those are almost
all black.  This script writes:

    <stem>_color.png     class colors
    <stem>_overlay.png   RGB blended with the class colors
    preview.png          RGB | color | overlay side by side

The palette comes from ``configs/classes.yaml`` -- add a class there and it is
previewed automatically.

Example::

    python scripts/visualize_label.py \
        --sample-dir datasets/waam_official/train/frame_0001 \
        --labels label.png img_label.png pt_label.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.classes import DEFAULT_PATH, load_classes  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colorize label maps for preview")
    p.add_argument("--sample-dir", required=True)
    p.add_argument("--labels", nargs="+",
                   default=["label.png", "img_label.png", "pt_label.png"],
                   help="label files inside --sample-dir")
    p.add_argument("--rgb", default="rgb.png")
    p.add_argument("--out-dir", default="", help="default: sample-dir")
    p.add_argument("--alpha", default=0.5, type=float,
                   help="overlay opacity of the label colors")
    p.add_argument("--max-width", default=1600, type=int,
                   help="downscale saved images to this width; 0 keeps native")
    p.add_argument("--classes", default=str(DEFAULT_PATH),
                   help="class definition YAML")
    return p


def colorize(label: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return lut[label]


def _resize_width(image: np.ndarray, width: int, nearest: bool = False) -> np.ndarray:
    if width <= 0 or image.shape[1] <= width:
        return image
    h = max(1, int(round(image.shape[0] * width / image.shape[1])))
    mode = Image.NEAREST if nearest else Image.BILINEAR
    return np.asarray(Image.fromarray(image).resize((width, h), mode))


def main() -> None:
    args = build_parser().parse_args()
    sample = Path(args.sample_dir)
    out_dir = Path(args.out_dir) if args.out_dir else sample
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb = None
    rgb_path = sample / args.rgb
    if rgb_path.exists():
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))

    cfg = load_classes(args.classes)
    lut = cfg.color_lut()
    panels = []
    for name in args.labels:
        path = sample / name
        if not path.exists():
            print(f"[skip] {path}")
            continue

        label = np.asarray(Image.open(path).convert("L"))
        color = colorize(label, lut)

        if rgb is not None:
            if rgb.shape[:2] != label.shape[:2]:
                rgb_i = np.asarray(
                    Image.fromarray(rgb).resize(
                        (label.shape[1], label.shape[0]), Image.BICUBIC
                    )
                )
            else:
                rgb_i = rgb
            overlay = (
                rgb_i.astype(np.float32) * (1.0 - args.alpha)
                + color.astype(np.float32) * args.alpha
            ).clip(0, 255).astype(np.uint8)
        else:
            rgb_i = None
            overlay = color

        color_out = _resize_width(color, args.max_width, nearest=True)
        overlay_out = _resize_width(overlay, args.max_width)
        Image.fromarray(color_out).save(out_dir / f"{path.stem}_color.png")
        Image.fromarray(overlay_out).save(out_dir / f"{path.stem}_overlay.png")
        color = color_out
        overlay = overlay_out
        if rgb_i is not None:
            rgb_i = _resize_width(rgb_i, args.max_width)

        vals, counts = np.unique(label, return_counts=True)
        stats = ", ".join(
            f"{cfg.name_of(v)}:{int(c)}" for v, c in zip(vals, counts)
        )
        print(f"[label] {name}: {stats}")

        if rgb_i is not None:
            panels.extend([rgb_i, color, overlay])
        else:
            panels.append(color)

    if panels:
        h = max(p.shape[0] for p in panels)
        sep = np.full((h, 8, 3), 255, dtype=np.uint8)
        canvas = []
        for i, p in enumerate(panels):
            if i:
                canvas.append(sep)
            canvas.append(p)
        preview = np.concatenate(canvas, axis=1)
        Image.fromarray(preview).save(out_dir / "preview.png")
        print(f"[preview] {out_dir / 'preview.png'}")


if __name__ == "__main__":
    main()
