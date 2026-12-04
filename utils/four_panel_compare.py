"""Compose a four-panel RGB/full/shared comparison for one blind frame."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.classes import load_classes


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-dir", required=True)
    p.add_argument("--full", required=True, help="fi_mode=full label PNG")
    p.add_argument("--shared", required=True, help="fi_mode=shared label PNG")
    p.add_argument("--out", required=True)
    p.add_argument("--classes", default="configs/classes.yaml")
    p.add_argument("--crop", nargs=4, type=int, default=None,
                   metavar=("X0", "Y0", "X1", "Y1"))
    p.add_argument("--width", type=int, default=900)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--stats-out", default="")
    return p


def colorize(label: np.ndarray, cfg) -> Image.Image:
    lut = np.zeros((256, 3), dtype=np.uint8)
    for cdef in cfg.classes.values():
        lut[int(cdef.id)] = np.asarray(cdef.color, dtype=np.uint8)
    return Image.fromarray(lut[label])


def crop_box(img: Image.Image, box) -> Image.Image:
    if box is None:
        return img
    return img.crop(tuple(int(v) for v in box))


def fit(img: Image.Image, width: int) -> Image.Image:
    h = max(1, round(img.height * width / img.width))
    return img.resize((width, h), Image.Resampling.LANCZOS)


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_classes(args.classes)
    sample = Path(args.sample_dir)
    rgb = Image.open(sample / "rgb.png").convert("RGB")
    full = np.asarray(Image.open(args.full).convert("L"))
    shared = np.asarray(Image.open(args.shared).convert("L"))
    if full.shape != shared.shape or full.shape != (rgb.height, rgb.width):
        raise ValueError(
            f"size mismatch: rgb={rgb.size}, full={full.shape}, shared={shared.shape}"
        )

    x0, y0, x1, y1 = args.crop if args.crop else (0, 0, rgb.width, rgb.height)
    rgb_c = crop_box(rgb, (x0, y0, x1, y1))
    full_c = crop_box(colorize(full, cfg), (x0, y0, x1, y1))
    shared_c = crop_box(colorize(shared, cfg), (x0, y0, x1, y1))
    overlay = Image.blend(
        rgb_c.convert("RGBA"), shared_c.convert("RGBA"), alpha=args.alpha
    ).convert("RGB")

    panels = [
        ("RGB", rgb_c),
        ("full", full_c),
        ("shared", shared_c),
        ("shared overlay", overlay),
    ]
    panels = [(name, fit(img, args.width)) for name, img in panels]
    gap, header = 12, 34
    h = max(img.height for _, img in panels)
    canvas = Image.new(
        "RGB", (2 * args.width + 3 * gap, 2 * (h + header) + 3 * gap),
        (28, 28, 28),
    )
    draw = ImageDraw.Draw(canvas)
    for i, (name, img) in enumerate(panels):
        col, row = i % 2, i // 2
        x = gap + col * (args.width + gap)
        y = gap + row * (h + header + gap)
        canvas.paste(img, (x, y + header))
        draw.text((x, y + 8), name, fill=(255, 255, 255))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)
    print(f"[four-panel] saved {out} ({canvas.width}x{canvas.height})")

    region = (slice(y0, y1), slice(x0, x1))
    stats = {}
    for name, arr in (("full", full), ("shared", shared)):
        sub = arr[region]
        stats[name] = {
            cfg.name_of(int(c)): int((sub == int(c)).sum())
            for c in np.unique(sub) if int(c) in cfg.classes
        }
        stats[name]["defect_px"] = int((sub >= 2).sum())
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if args.stats_out:
        Path(args.stats_out).write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()